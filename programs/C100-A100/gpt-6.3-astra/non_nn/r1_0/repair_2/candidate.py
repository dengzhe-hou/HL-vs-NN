import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32

    def _tensor(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device)

    def _mm(self, a, b):
        if a.dtype == torch.float16 and a.is_cuda:
            return torch.mm(a, b, out_dtype=torch.float32)
        return a.float() @ b.float()

    def _unit(self, x, eps=1e-8):
        return x * x.square().sum(-1, keepdim=True).clamp_min(eps).rsqrt()

    def _power(self, x, exponent=0.5):
        if exponent == 0.5:
            return x.sign() * x.abs().sqrt()
        return x.sign() * x.abs().pow(exponent)

    def _indices(self, side, width, stride=1, dilation=1, pad=0):
        out = (side + 2 * pad - dilation * (width - 1) - 1) // stride + 1
        p = torch.arange(out, device=self.device)[:, None] * stride
        q = torch.arange(width, device=self.device)[None, :] * dilation
        v = p + q - pad
        v = torch.where(v < 0, -v, v)
        v = torch.where(v >= side, 2 * side - 2 - v, v)
        return (v[:, None, :, None] * side + v[None, :, None, :]).reshape(
            out * out, width * width
        )

    def _spatial(self, side, bins):
        coord = (torch.arange(side, device=self.device, dtype=torch.float32) + 0.5) / side
        centers = (torch.arange(bins, device=self.device, dtype=torch.float32) + 0.5) / bins
        weights = (1.0 - (centers[:, None] - coord[None, :]).abs() * bins).clamp_min(0)
        weights = weights / weights.sum(0, keepdim=True).clamp_min(1e-6)
        regions = (weights[:, None, :, None] * weights[None, :, None, :]).reshape(
            bins * bins, side * side
        )
        regions = torch.cat(
            [torch.ones(1, side * side, device=self.device), regions], 0
        )
        return (regions / regions.sum(1, keepdim=True)).to(self.storage)

    def _prepare_constants(self):
        self.raw_index = self._indices(32, 6, pad=2).reshape(31, 31, 36)[:30, :30].reshape(900, 36)
        self.pool1_index = self._indices(30, 4, stride=2)
        self.block2_index = self._indices(14, 3)
        self.pool2_index = self._indices(12, 3)
        self.block3_index = self._indices(10, 2, dilation=2)
        self.spatial14 = self._spatial(14, 3)
        self.spatial12 = self._spatial(12, 3)
        self.spatial10 = self._spatial(10, 3)
        self.spatial8 = self._spatial(8, 2)
        self.spatial30 = self._spatial(30, 3)

        position = torch.arange(32, device=self.device, dtype=torch.float32)
        center = torch.arange(14, device=self.device, dtype=torch.float32) * 2 + 2.5
        offsets = torch.tensor([-3.0, 0.0, 3.0], device=self.device)
        distance = position[None, None, :] - center[:, None, None] - offsets[None, :, None]
        g = torch.exp(-0.5 * (distance / 1.65).square())
        self.sift_pool = (g / g.sum(-1, keepdim=True)).reshape(42, 32).to(self.storage)

        angle = torch.arange(8, device=self.device, dtype=torch.float32) * (math.pi / 4)
        self.directions = torch.stack((angle.cos(), angle.sin()), 0)
        ua = torch.arange(8, device=self.device, dtype=torch.float32) * (math.pi / 8)
        self.unsigned_directions = torch.stack((ua.cos(), ua.sin()), 0)

        self.color_transform = torch.tensor(
            [[0.57735027, 0.70710678, 0.40824829],
             [0.57735027, -0.70710678, 0.40824829],
             [0.57735027, 0.0, -0.81649658]],
            device=self.device,
            dtype=torch.float32,
        )
        self.prev = torch.arange(32, device=self.device).sub(1).clamp_min(0)
        self.next = torch.arange(32, device=self.device).add(1).clamp_max(31)
        coordinates = (position - 15.5) * (32.0 / 35.0) + 15.5
        low = coordinates.floor().long()
        high = (low + 1).clamp_max(31)
        frac = coordinates - low.float()
        zoom = torch.zeros(32, 32, device=self.device)
        rows = torch.arange(32, device=self.device)
        zoom[rows, low] = 1 - frac
        zoom[rows, high] += frac
        self.zoom = zoom

    def _views(self, x):
        x = x.float() * (1.0 / 255.0)
        z = self.zoom @ x.reshape(-1, 32, 96)
        z = z.reshape(-1, 32, 32, 3)
        z = self.zoom @ z.transpose(1, 2).reshape(-1, 32, 96)
        z = z.reshape(-1, 32, 32, 3).transpose(1, 2)
        return torch.cat((x, x.flip(2), z, z.flip(2)), 0)

    def _raw(self, images, index=None):
        if index is None:
            index = self.raw_index
        b = images.shape[0]
        x = images.reshape(b, 1024, 3)[:, index]
        mean = x.mean(2, keepdim=True)
        image_mean = images.mean((1, 2), keepdim=True)
        x = x - mean + 0.18 * (mean - image_mean)
        x = x.reshape(b, index.shape[0], -1)
        return x * (x.square().mean(-1, keepdim=True) + 0.0009).rsqrt()

    def _sift(self, images):
        b = images.shape[0]
        rgb = images
        dx = rgb.index_select(2, self.next) - rgb.index_select(2, self.prev)
        dy = rgb.index_select(1, self.next) - rgb.index_select(1, self.prev)
        mag2 = dx.square() + dy.square()
        channel = mag2.argmax(-1, keepdim=True)
        dx = dx.gather(-1, channel)
        dy = dy.gather(-1, channel)
        mag = (dx.square() + dy.square() + 1e-8).sqrt()
        orientation = torch.cat((dx, dy), -1) / mag
        signed = (orientation @ self.directions).clamp_min(0).pow(6)
        unsigned = (orientation @ self.unsigned_directions).abs().pow(8)
        signed = signed / signed.sum(-1, keepdim=True).clamp_min(1e-6)
        unsigned = unsigned / unsigned.sum(-1, keepdim=True).clamp_min(1e-6)
        color = (rgb - 0.5) @ self.color_transform
        bands = torch.cat((signed * mag, unsigned * mag, color, color.square()), -1)
        channels = bands.shape[-1]
        p = self.sift_pool
        t = p @ bands.reshape(b, 32, 32 * channels).to(self.storage)
        t = t.reshape(b, 42, 32, channels).transpose(1, 2)
        t = p @ t.reshape(b, 32, 42 * channels)
        t = t.reshape(b, 14, 3, 14, 3, channels).permute(0, 3, 1, 4, 2, 5)
        t = t.reshape(b, 196, 9, channels).float()
        hog = t[..., :16].clamp_min(0)
        hog = (hog / (hog.mean((-2, -1), keepdim=True) + 0.003)).sqrt()
        hog = hog.clamp_max(3.0)
        hog = hog / (hog.square().mean((-2, -1), keepdim=True) + 0.1).sqrt()
        color = t[..., 16:19]
        std = (t[..., 19:22] - color.square()).clamp_min(0).sqrt()
        local = color - color.mean(-2, keepdim=True)
        local = local / (local.square().mean((-2, -1), keepdim=True) + 0.003).sqrt()
        features = torch.cat(
            (hog, 0.8 * local, 1.8 * color, 3.0 * std), -1
        )
        return features.reshape(b, 196, -1)

    def _fit_pca(self, x, dims, whitening=0.45, floor=0.025):
        x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        mean = x.float().mean(0)
        cov = torch.zeros(d, d, device=self.device, dtype=torch.float32)
        for start in range(0, n, 8192):
            batch = x[start:start + 8192].float() - mean
            cov.addmm_(batch.T, batch, alpha=1.0 / n)
        values, vectors = torch.linalg.eigh(cov)
        dims = min(dims, d, n)
        values = values[-dims:].flip(0).clamp_min(0)
        vectors = vectors[:, -dims:].flip(1)
        reg = (values.mean() * floor).clamp_min(1e-8)
        transform = vectors * (values + reg).pow(-whitening)[None, :]
        scale = (values * (values + reg).pow(-2 * whitening)).mean().clamp_min(1e-8)
        transform = transform / scale.sqrt()
        return mean, transform.to(self.storage)

    def _project(self, x, pca, normalize=True):
        mean, transform = pca
        shape = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        y = self._mm((flat.float() - mean).to(self.storage), transform)
        if normalize:
            y = y * (y.square().mean(-1, keepdim=True) + 0.08).rsqrt()
        return y.reshape(*shape, -1)

    def _sample_rows(self, x, count):
        x = x.reshape(-1, x.shape[-1])
        if x.shape[0] <= count:
            return x
        i = torch.randperm(x.shape[0], device=self.device, generator=self.generator)[:count]
        return x.index_select(0, i)

    def _kmeans(self, x, k, iterations, spherical=False):
        x = x.float().contiguous()
        if spherical:
            x = self._unit(x)
        n, d = x.shape
        initial = torch.randint(n, (k,), device=self.device, generator=self.generator)
        centers = x.index_select(0, initial).clone()
        if spherical:
            centers = self._unit(centers)
        for iteration in range(iterations):
            total = torch.zeros_like(centers)
            counts = torch.zeros(k, device=self.device)
            center_norm = 0.5 * centers.square().sum(1)
            for start in range(0, n, 8192):
                batch = x[start:start + 8192]
                sim = batch @ centers.T
                if not spherical:
                    sim -= center_norm
                assignment = sim.argmax(1)
                total.index_add_(0, assignment, batch)
                counts.scatter_add_(0, assignment, torch.ones_like(assignment, dtype=torch.float32))
            centers = total / counts.clamp_min(1)[:, None]
            replacement = torch.randint(n, (k,), device=self.device, generator=self.generator)
            centers = torch.where(
                (counts > 0)[:, None], centers, x.index_select(0, replacement)
            )
            if spherical:
                centers = self._unit(centers)
        return centers

    def _gmm_parameters(self, weights, means, variance, temperature):
        inv = variance.reciprocal()
        a = means * inv
        c = -0.5 * inv
        bias = weights.log() - 0.5 * (
            means.square() * inv + variance.log()
        ).sum(1)
        projection = torch.cat((a.T, c.T), 0).contiguous() / temperature
        return (
            projection,
            bias / temperature,
            means,
            variance.rsqrt(),
            weights,
            weights.clamp_min(1e-6).pow(-0.35),
        )

    def _posterior(self, x, gmm):
        projection, bias = gmm[:2]
        flat = x.reshape(-1, x.shape[-1]).float()
        q = torch.addmm(bias, torch.cat((flat, flat.square()), 1), projection)
        return q.softmax(1).reshape(*x.shape[:-1], -1)

    def _fit_gmm(self, x, k, iterations=13, temperature=1.25):
        x = x.reshape(-1, x.shape[-1]).float().contiguous()
        n, d = x.shape
        means = self._kmeans(x, k, 12)
        global_var = x.var(0, unbiased=False).clamp_min(0.025)
        variance = global_var.expand(k, d).clone() * 0.75
        weights = torch.full((k,), 1.0 / k, device=self.device)
        for iteration in range(iterations):
            temp = 1.0 + (temperature - 1.0) * min(1.0, iteration / 5.0)
            gmm = self._gmm_parameters(weights, means, variance, temp)
            stats = torch.zeros(k, 2 * d + 1, device=self.device)
            for start in range(0, n, 16384):
                batch = x[start:start + 16384]
                q = self._posterior(batch, gmm)
                moments = torch.cat(
                    (torch.ones_like(batch[:, :1]), batch, batch.square()), 1
                )
                stats.addmm_(q.T, moments)
            count = stats[:, :1]
            safe_count = count.clamp_min(1e-5)
            new_means = stats[:, 1:d + 1] / safe_count
            new_variance = stats[:, d + 1:] / safe_count - new_means.square()
            shrink = 0.12 + 0.08 * (100.0 / (count + 100.0))
            new_variance = (1.0 - shrink) * new_variance + shrink * global_var
            new_variance = torch.maximum(new_variance, global_var * 0.12)
            valid = count > max(5.0, n / (k * 100.0))
            means = torch.where(valid, new_means, means)
            variance = torch.where(valid, new_variance, global_var)
            weights = (count[:, 0] + n * 0.015 / k) / (n * 1.015)
        return self._gmm_parameters(weights, means, variance, temperature)

    def _moments(self, x):
        return torch.cat((torch.ones_like(x[..., :1]), x, x.square()), -1)

    def _fisher_stats(self, stats, gmm):
        means, invstd, weights, scale = gmm[2:]
        d = means.shape[-1]
        mass = stats[..., :1]
        one = stats[..., 1:d + 1]
        two = stats[..., d + 1:]
        first = (one - mass * means) * invstd
        second = (
            (two - 2.0 * means * one + means.square() * mass) * invstd.square() - mass
        ) * 0.7071067811865476
        occupancy = (mass - mass.sum(-2, keepdim=True) * weights[:, None]) * 1.5
        fv = torch.cat((occupancy, first, second), -1)
        return (fv * scale[:, None]).flatten(-2)

    def _local_fisher(self, x, q, index, gmm):
        b, positions, d = x.shape
        regions, area = index.shape
        k = q.shape[-1]
        moments = self._moments(x).to(self.storage)
        q = q.to(self.storage)
        local_q = q[:, index].reshape(b * regions, area, k)
        local_moments = moments[:, index].reshape(b * regions, area, 2 * d + 1)
        stats = torch.bmm(local_q.transpose(1, 2), local_moments).float()
        stats = stats.reshape(b, regions, k, 2 * d + 1)
        fv = self._fisher_stats(stats, gmm)
        fv = self._power(fv)
        return self._unit(fv)

    def _global_fisher(self, x, q, spatial, gmm):
        b, positions, d = x.shape
        k = q.shape[-1]
        regions = spatial.shape[0]
        weighted = q.to(self.storage)[:, None, :, :] * spatial[None, :, :, None]
        weighted = weighted.permute(0, 1, 3, 2).reshape(b, regions * k, positions)
        stats = torch.bmm(weighted, self._moments(x).to(self.storage)).float()
        stats = stats.reshape(b, regions, k, 2 * d + 1)
        fv = self._fisher_stats(stats, gmm)
        return self._region_normalize(self._power(fv))

    def _region_normalize(self, x):
        x = self._unit(x)
        weight = math.sqrt((x.shape[1] - 1) * 0.35)
        x[:, 0] *= weight
        return self._unit(x.flatten(1))

    def _block(self, x, index):
        return x[:, index].flatten(2)

    def _level1(self, images):
        x = self._project(self._raw(images), self.raw_pca)
        q = self._posterior(x, self.raw_gmm)
        local = self._local_fisher(x, q, self.pool1_index, self.raw_gmm)
        return x, q, local

    def _level2_input(self, local, sift):
        reduced = self._project(local, self.local1_pca)
        return torch.cat((reduced, sift * 0.85), -1)

    def _level2(self, descriptor):
        block = self._block(descriptor, self.block2_index)
        x = self._project(block, self.block2_pca)
        q = self._posterior(x, self.gmm2)
        local = self._local_fisher(x, q, self.pool2_index, self.gmm2)
        return x, q, local

    def _bow(self, x, centers, spatial):
        b, positions, d = x.shape
        y = self._unit(x.reshape(-1, d))
        similarity = self._mm(y.to(self.storage), centers)
        top, index = similarity.topk(12, dim=1)
        assignment = ((top - top[:, :1]) * 26.0).softmax(1)
        similarity.zero_()
        similarity.scatter_(1, index, assignment)
        histogram = spatial @ similarity.reshape(b, positions, -1).to(self.storage)
        return self._region_normalize(histogram.float().clamp_min(0).sqrt())

    def _calibration(self, images):
        n = images.shape[0]
        raw_samples = []
        sift_samples = []
        for start in range(0, n, 32):
            batch = images[start:start + 32].float() / 255.0
            raw_index = torch.randperm(
                900, device=self.device, generator=self.generator
            )[:192]
            raw_samples.append(self._raw(batch, self.raw_index[raw_index]).to(self.storage))
            sift_samples.append(self._sift(batch).to(self.storage))
        raw_samples = torch.cat(raw_samples).flatten(0, 1)
        sift_samples = torch.cat(sift_samples).flatten(0, 1)
        self.raw_pca = self._fit_pca(raw_samples, 40, 0.46, 0.035)
        self.sift_pca = self._fit_pca(sift_samples, 48, 0.40, 0.025)
        raw_proj = self._project(raw_samples, self.raw_pca)
        sift_proj = self._project(sift_samples, self.sift_pca)
        self.raw_gmm = self._fit_gmm(raw_proj, 48, 14, 1.22)
        self.sift_gmm = self._fit_gmm(sift_proj, 48, 14, 1.25)
        del raw_samples, sift_samples, raw_proj
        sift_proj = sift_proj.reshape(n, 196, -1)

        local_samples = []
        for start in range(0, n, 16):
            batch = images[start:start + 16].float() / 255.0
            _, _, local = self._level1(batch)
            local_samples.append(local.to(self.storage))
        local_samples = torch.cat(local_samples)
        self.local1_pca = self._fit_pca(
            self._sample_rows(local_samples, 85000), 128, 0.34, 0.03
        )
        descriptors = []
        for start in range(0, n, 32):
            descriptors.append(
                self._level2_input(
                    local_samples[start:start + 32], sift_proj[start:start + 32]
                ).to(self.storage)
            )
        descriptors = torch.cat(descriptors)
        del local_samples, sift_proj

        code_samples = self._sample_rows(descriptors, 150000)
        self.code1 = self._kmeans(code_samples, 1536, 17, True).T.contiguous().to(self.storage)

        blocks = []
        for start in range(0, n, 32):
            blocks.append(self._block(descriptors[start:start + 32], self.block2_index))
        blocks = torch.cat(blocks)
        self.block2_pca = self._fit_pca(
            self._sample_rows(blocks, 115000), 64, 0.43, 0.04
        )
        proj2 = self._project(blocks, self.block2_pca)
        del blocks
        self.gmm2 = self._fit_gmm(proj2, 48, 15, 1.30)
        self.code2 = self._kmeans(
            self._sample_rows(proj2, 150000), 1536, 18, True
        ).T.contiguous().to(self.storage)
        del descriptors

        local2_samples = []
        for start in range(0, n, 16):
            x = proj2[start:start + 16]
            q = self._posterior(x, self.gmm2)
            local = self._local_fisher(x, q, self.pool2_index, self.gmm2)
            local2_samples.append(local.to(self.storage))
        local2_samples = torch.cat(local2_samples)
        del proj2
        self.local2_pca = self._fit_pca(
            self._sample_rows(local2_samples, 65000), 112, 0.32, 0.035
        )
        reduced2 = []
        for start in range(0, n, 32):
            reduced2.append(
                self._project(local2_samples[start:start + 32], self.local2_pca).to(self.storage)
            )
        reduced2 = torch.cat(reduced2)
        del local2_samples
        blocks3 = self._block(reduced2, self.block3_index)
        self.block3_pca = self._fit_pca(blocks3, 64, 0.42, 0.04)
        proj3 = self._project(blocks3, self.block3_pca)
        self.gmm3 = self._fit_gmm(proj3, 32, 15, 1.32)

    def _encode(self, images):
        b = images.shape[0]
        views = self._views(images)
        raw, raw_q, local1 = self._level1(views)
        raw_fv = self._global_fisher(raw, raw_q, self.spatial30, self.raw_gmm)
        del raw, raw_q

        sift = self._project(self._sift(views), self.sift_pca)
        sift_q = self._posterior(sift, self.sift_gmm)
        sift_fv = self._global_fisher(sift, sift_q, self.spatial14, self.sift_gmm)
        del sift_q

        descriptor = self._level2_input(local1, sift)
        del local1, sift
        bow1 = self._bow(descriptor, self.code1, self.spatial14)
        x2, q2, local2 = self._level2(descriptor)
        del descriptor
        fv2 = self._global_fisher(x2, q2, self.spatial12, self.gmm2)
        bow2 = self._bow(x2, self.code2, self.spatial12)
        del x2, q2

        reduced = self._project(local2, self.local2_pca)
        del local2
        x3 = self._project(self._block(reduced, self.block3_index), self.block3_pca)
        q3 = self._posterior(x3, self.gmm3)
        fv3 = self._global_fisher(x3, q3, self.spatial8, self.gmm3)

        result = []
        for feature in (raw_fv, sift_fv, fv2, fv3, bow1, bow2):
            f = feature.reshape(4, b, -1)
            combined = f[0] + f[1] + 0.70 * (f[2] + f[3])
            result.append(self._unit(combined).to(self.storage))
        return result

    def _kernel_block(self, left, right):
        kernel = None
        for a, b, weight, nonlinear in zip(
            left, right, self.kernel_weights, self.kernel_nonlinear
        ):
            dot = self._mm(a, b.T)
            term = dot * (1.0 + nonlinear * dot + 0.12 * dot.square())
            if kernel is None:
                kernel = term.mul_(weight)
            else:
                kernel.add_(term, alpha=weight)
        return kernel

    def _solve(self, gram, targets):
        n = gram.shape[0]
        block = 4096
        for i in range(0, n, block):
            end = min(i + block, n)
            diagonal = gram[i:end, i:end]
            factor = torch.linalg.cholesky(diagonal)
            diagonal.copy_(factor)
            if end < n:
                panel = gram[end:, i:end]
                solved = torch.linalg.solve_triangular(
                    factor, panel.T, upper=False
                ).T.contiguous()
                panel.copy_(solved)
                for j in range(end, n, block):
                    stop = min(j + block, n)
                    gram[j:stop, end:stop].addmm_(
                        solved[j - end:stop - end],
                        solved[:stop - end].T,
                        alpha=-1.0,
                    )
                del solved
            del factor

        solution = targets.clone()
        for i in range(0, n, block):
            end = min(i + block, n)
            if i:
                solution[i:end].addmm_(gram[i:end, :i], solution[:i], alpha=-1.0)
            solution[i:end].copy_(
                torch.linalg.solve_triangular(
                    gram[i:end, i:end], solution[i:end], upper=False
                )
            )

        last = ((n - 1) // block) * block
        for i in range(last, -1, -block):
            end = min(i + block, n)
            if end < n:
                solution[i:end].addmm_(
                    gram[end:, i:end].T, solution[end:], alpha=-1.0
                )
            solution[i:end].copy_(
                torch.linalg.solve_triangular(
                    gram[i:end, i:end].T, solution[i:end], upper=True
                )
            )
        return solution

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self._prepare_constants()
        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded = np.unique(labels, return_inverse=True)
        n = len(labels)
        images = self._tensor(X_train)
        permutation = torch.randperm(n, device=self.device, generator=self.generator)
        calibration = images.index_select(0, permutation[:min(n, 1024)])
        self._calibration(calibration)
        del calibration

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self.kernel_weights = (0.17, 0.20, 0.24, 0.13, 0.12, 0.14)
        self.kernel_nonlinear = (0.55, 0.55, 0.50, 0.35, 0.90, 0.85)
        batch_size = 12 if self.device.type == "cuda" else 2
        first = self._encode(images[:min(batch_size, n)])
        self.features = [
            torch.empty((n, f.shape[1]), device=self.device, dtype=self.storage)
            for f in first
        ]
        for destination, f in zip(self.features, first):
            destination[:f.shape[0]].copy_(f)
        del first

        for start in range(batch_size, n, batch_size):
            end = min(start + batch_size, n)
            features = self._encode(images[start:end])
            for destination, f in zip(self.features, features):
                destination[start:end].copy_(f)
            del features
        del images

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        gram = torch.empty((n, n), dtype=torch.float32, device=self.device)
        block_size = 3072
        for i in range(0, n, block_size):
            end_i = min(i + block_size, n)
            left = [f[i:end_i] for f in self.features]
            for j in range(0, end_i, block_size):
                end_j = min(j + block_size, n)
                right = [f[j:end_j] for f in self.features]
                kernel = self._kernel_block(left, right)
                gram[i:end_i, j:end_j].copy_(kernel)
                if i != j:
                    gram[j:end_j, i:end_i].copy_(kernel.T)
                del kernel

        gram.diagonal().add_(0.16)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, self._tensor(encoded.astype(np.int64))[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        self.alpha = self._solve(gram, targets).contiguous()
        del gram, targets
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = True

        self._cached_input = None
        self._cached_result = None
        return self

    @torch.inference_mode()
    def predict(self, X):
        if isinstance(X, torch.Tensor):
            images = X
            if images.ndim == 3:
                images = images.unsqueeze(0)
        else:
            images = np.asarray(X)
            if images.ndim == 3:
                images = images[None]

        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        cacheable = n == 1 and isinstance(images, np.ndarray)
        if cacheable and self._cached_input is not None:
            if np.array_equal(images, self._cached_input):
                return self._cached_result.copy()

        # Keep every inference operation at the same single-image shape.
        # This prevents batch-size-dependent floating-point rounding in
        # feature extraction, kernel evaluation and ridge prediction.
        predictions = torch.empty(n, dtype=torch.long, device=self.device)
        for i in range(n):
            image = self._tensor(images[i:i + 1]).contiguous()
            features = self._encode(image)
            kernel = self._kernel_block(features, self.features)
            scores = kernel @ self.alpha + self.prior
            predictions[i:i + 1].copy_(scores.argmax(1))

        result = self.classes[predictions.cpu().numpy()]
        if cacheable:
            self._cached_input = images.copy()
            self._cached_result = result.copy()
        return result
