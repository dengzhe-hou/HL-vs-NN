import math
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=24, ridge=3.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, x):
        x = np.ascontiguousarray(x)
        return torch.as_tensor(x, device=self.device).permute(0, 3, 1, 2).float().div_(255.0)

    @staticmethod
    def _normalize(x, dim=-1):
        return x / x.square().sum(dim=dim, keepdim=True).clamp_min(1e-12).sqrt()

    @staticmethod
    def _pool(x, size):
        b, c, h, w = x.shape
        return x.reshape(b, c, h // size, size, w // size, size).mean((3, 5))

    def _maps(self, rgb):
        gray = (
            0.299 * rgb[:, 0]
            + 0.587 * rgb[:, 1]
            + 0.114 * rgb[:, 2]
        )
        dx = torch.empty_like(gray)
        dy = torch.empty_like(gray)
        dx[:, :, 1:-1] = 0.5 * (gray[:, :, 2:] - gray[:, :, :-2])
        dx[:, :, 0] = gray[:, :, 1] - gray[:, :, 0]
        dx[:, :, -1] = gray[:, :, -1] - gray[:, :, -2]
        dy[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
        dy[:, 0] = gray[:, 1] - gray[:, 0]
        dy[:, -1] = gray[:, -1] - gray[:, -2]

        magnitude = (dx.square() + dy.square() + 1e-12).sqrt()
        angle = torch.remainder(torch.atan2(dy, dx), math.pi) * (8.0 / math.pi)
        lower = angle.floor().long()
        fraction = angle - lower
        hog = torch.zeros(
            (len(rgb), 8, 32, 32), device=self.device, dtype=torch.float32
        )
        hog.scatter_add_(
            1, (lower % 8).unsqueeze(1),
            (magnitude * (1.0 - fraction)).unsqueeze(1)
        )
        hog.scatter_add_(
            1, ((lower + 1) % 8).unsqueeze(1),
            (magnitude * fraction).unsqueeze(1)
        )
        return hog

    def _local(self, rgb, hog=None):
        if hog is None:
            hog = self._maps(rgb)
        descriptors = []
        for cell in (2, 4):
            h = self._pool(hog, cell)
            c = self._pool(rgb, cell)
            h = h.unfold(2, 4, 1).unfold(3, 4, 1)
            c = c.unfold(2, 4, 1).unfold(3, 4, 1)
            h = h.permute(0, 2, 3, 1, 4, 5).reshape(len(rgb), -1, 128)
            c = c.permute(0, 2, 3, 1, 4, 5).reshape(len(rgb), -1, 48)
            h = h / h.sum(-1, keepdim=True).clamp_min(1e-8)
            h = h.clamp_min(0).sqrt()
            h = self._normalize(h.clamp_max(0.25))
            descriptors.append(torch.cat((h, 0.45 * (c - 0.5)), dim=-1))
        return torch.cat(descriptors, dim=1)

    @staticmethod
    def _raw_patches(rgb):
        p = rgb.unfold(2, 6, 1).unfold(3, 6, 1)
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(len(rgb), 729, 108)
        p = p - p.mean(-1, keepdim=True)
        return p / (p.square().mean(-1, keepdim=True) + 10.0 / 65025.0).sqrt()

    def _sample_descriptors(self, images, rng):
        ids = rng.permutation(len(images))[:min(2048, len(images))]
        locals_out = []
        patches_out = []
        for start in range(0, len(ids), 64):
            rgb = self._images(images[ids[start:start + 64]])
            local = self._local(rgb)
            patch = self._raw_patches(rgb)
            li = torch.as_tensor(
                rng.integers(0, local.shape[1], size=(len(rgb), 40)),
                device=self.device
            )
            pi = torch.as_tensor(
                rng.integers(0, patch.shape[1], size=(len(rgb), 40)),
                device=self.device
            )
            rows = torch.arange(len(rgb), device=self.device)[:, None]
            locals_out.append(local[rows, li].reshape(-1, local.shape[-1]))
            patches_out.append(patch[rows, pi].reshape(-1, 108))
        return torch.cat(locals_out), torch.cat(patches_out)

    def _kmeans(self, x, k, iterations, spherical=False):
        n, d = x.shape
        centers = x[torch.randperm(n, device=self.device)[:k]].clone()
        if spherical:
            centers = self._normalize(centers)

        for _ in range(iterations):
            sums = torch.zeros((k, d), device=self.device)
            counts = torch.zeros(k, device=self.device)
            c2 = centers.square().sum(1)
            for start in range(0, n, 8192):
                z = x[start:start + 8192]
                distances = c2[None] - 2.0 * (z @ centers.T)
                assignment = distances.argmin(1)
                sums.index_add_(0, assignment, z)
                counts.index_add_(0, assignment, torch.ones_like(assignment, dtype=x.dtype))
            empty = counts < 0.5
            centers = sums / counts.clamp_min(1)[:, None]
            if empty.any():
                number = int(empty.sum().item())
                replacements = torch.randint(n, (number,), device=self.device)
                centers[empty] = x[replacements]
            if spherical:
                centers = self._normalize(centers)
        return centers

    def _prepare_gmm(self, local):
        self.pca_mean = local.mean(0)
        z = local - self.pca_mean
        covariance = (z.T @ z) / len(z)
        values, vectors = torch.linalg.eigh(covariance)
        dims = min(self.dims, local.shape[1])
        values = values[-dims:].clamp_min(1e-5)
        self.pca_matrix = vectors[:, -dims:] / values.pow(0.25)[None]
        z = z @ self.pca_matrix
        self.local_scale = z.std(0, unbiased=False).clamp_min(0.03)
        self.pca_matrix = self.pca_matrix / self.local_scale[None]
        z = (local - self.pca_mean) @ self.pca_matrix

        k = min(self.components, len(z))
        means = self._kmeans(z, k, 15)
        variances = torch.ones_like(means)
        weights = torch.full((k,), 1.0 / k, device=self.device)
        variance_floor = 0.035

        for _ in range(18):
            count = torch.zeros(k, device=self.device)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            inverse = variances.reciprocal()
            linear = means * inverse
            constant = (
                weights.clamp_min(1e-9).log()
                - 0.5 * (variances.log() + means.square() * inverse).sum(1)
            )
            for start in range(0, len(z), 8192):
                a = z[start:start + 8192]
                logits = (
                    a @ linear.T
                    - 0.5 * (a.square() @ inverse.T)
                    + constant
                )
                q = logits.softmax(-1)
                count += q.sum(0)
                first += q.T @ a
                second += q.T @ a.square()

            safe_count = count.clamp_min(1.0)
            updated_means = first / safe_count[:, None]
            updated_variances = (
                second / safe_count[:, None] - updated_means.square()
            ).clamp_min(variance_floor)
            alive = count > 1.0
            means = torch.where(alive[:, None], updated_means, means)
            variances = torch.where(
                alive[:, None], updated_variances, torch.ones_like(variances)
            )
            weights = count.clamp_min(1.0)
            weights /= weights.sum()

        self.gmm_mean = means
        self.gmm_inverse = variances.reciprocal()
        self.gmm_invstd = variances.rsqrt()
        self.gmm_weight_scale = weights.rsqrt()
        self.gmm_linear = means * self.gmm_inverse
        self.gmm_constant = (
            weights.log()
            - 0.5 * (variances.log() + means.square() * self.gmm_inverse).sum(1)
        )

    def _prepare_dictionary(self, patches):
        self.patch_mean = patches.mean(0)
        z = patches - self.patch_mean
        covariance = z.T @ z / len(z)
        values, vectors = torch.linalg.eigh(covariance)
        self.zca = (vectors * (values.clamp_min(0) + 0.1).rsqrt()[None]) @ vectors.T
        z = self._normalize(z @ self.zca)
        self.dictionary = self._kmeans(
            z, min(256, len(z)), iterations=25, spherical=True
        )

    def _prepare_spatial(self):
        coordinates = []
        scale_weights = []
        for grid in (13, 5):
            axis = (torch.arange(grid, device=self.device).float() + 0.5) / grid
            yy, xx = torch.meshgrid(axis, axis, indexing="ij")
            coordinates.append(torch.stack((yy.flatten(), xx.flatten()), dim=1))
            scale_weights.append(
                torch.full((grid * grid,), 1.0 / (grid * grid), device=self.device)
            )
        coordinates = torch.cat(coordinates)
        scale_weights = torch.cat(scale_weights)
        regions = [torch.ones(len(coordinates), device=self.device)]
        for row in range(2):
            for col in range(2):
                mask = (
                    ((coordinates[:, 0] >= 0.5) == bool(row))
                    & ((coordinates[:, 1] >= 0.5) == bool(col))
                )
                regions.append(mask.float())
        regions = torch.stack(regions) * scale_weights[None]
        self.fv_regions = regions / regions.sum(1, keepdim=True).clamp_min(1e-8)

        axis = torch.arange(27, device=self.device)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        region_index = (yy * 4 // 27) * 4 + xx * 4 // 27
        pooling = torch.zeros((16, 729), device=self.device)
        pooling.scatter_(0, region_index.flatten()[None], 1.0)
        self.patch_pooling = pooling / pooling.sum(1, keepdim=True)

    def _fisher(self, local):
        x = (local - self.pca_mean) @ self.pca_matrix
        q = (
            x @ self.gmm_linear.T
            - 0.5 * (x.square() @ self.gmm_inverse.T)
            + self.gmm_constant
        ).softmax(-1)

        b, n, k = q.shape
        weighted = q[:, None] * self.fv_regions[None, :, :, None]
        weighted = weighted.permute(0, 1, 3, 2).reshape(b, 5 * k, n)
        counts = weighted.sum(-1).reshape(b, 5, k, 1)
        first_moment = (weighted @ x).reshape(b, 5, k, -1)
        second_moment = (weighted @ x.square()).reshape(b, 5, k, -1)

        mu = self.gmm_mean[None, None]
        first = (first_moment - counts * mu) * self.gmm_invstd[None, None]
        second = (
            (
                second_moment
                - 2.0 * mu * first_moment
                + counts * mu.square()
            ) * self.gmm_inverse[None, None]
            - counts
        ) * (1.0 / math.sqrt(2.0))
        fv = torch.cat((first, second), dim=-1)
        fv *= self.gmm_weight_scale[None, None, :, None]
        fv = fv.sign() * fv.abs().clamp_min(1e-16).sqrt()
        fv = self._normalize(fv.reshape(b, 5, -1))
        return self._normalize(fv.reshape(b, -1))

    def _triangle(self, rgb):
        patches = self._raw_patches(rgb)
        patches = self._normalize((patches - self.patch_mean) @ self.zca)
        similarity = patches @ self.dictionary.T
        distances = (2.0 - 2.0 * similarity).clamp_min(1e-8).sqrt()
        activation = (distances.mean(-1, keepdim=True) - distances).clamp_min_(0)
        pooled = torch.einsum("pn,bnk->bpk", self.patch_pooling, activation)
        pooled = pooled.clamp_min(1e-12).sqrt()
        return self._normalize(pooled.flatten(1))

    def _appearance(self, rgb, hog):
        color = self._pool(rgb, 4).flatten(1) - 0.5
        coarse = self._pool(rgb, 8)
        variance = (
            self._pool(rgb.square(), 8) - coarse.square()
        ).clamp_min(0).sqrt().flatten(1)
        histogram = self._pool(hog, 8).flatten(1)
        histogram = self._normalize(histogram.clamp_min(1e-12).sqrt())
        return torch.cat(
            (
                0.65 * self._normalize(color),
                0.25 * self._normalize(variance),
                0.35 * histogram,
                0.35 * (rgb.mean((2, 3)) - 0.5),
            ),
            dim=1,
        )

    def _encode(self, rgb):
        hog = self._maps(rgb)
        fv = self._fisher(self._local(rgb, hog))
        triangle = self._triangle(rgb)
        appearance = self._appearance(rgb, hog)
        return torch.cat((fv, 1.25 * triangle, appearance), dim=1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        images = np.asarray(X_train)
        labels = np.asarray(y_train).reshape(-1)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images) != len(labels) or len(labels) == 0:
            raise ValueError("Training images and labels must have matching nonzero lengths.")

        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        rng = np.random.default_rng(int(seed))
        local, patch = self._sample_descriptors(images, rng)
        self._prepare_gmm(local)
        del local
        self._prepare_dictionary(patch)
        del patch
        self._prepare_spatial()

        n = len(images)
        c = len(self.classes)
        first = self._encode(self._images(images[:1]))
        d = first.shape[1]
        del first

        feature_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        features = torch.empty((2 * n, d), device=self.device, dtype=feature_dtype)
        targets = torch.as_tensor(
            np.tile(encoded_labels, 2), device=self.device, dtype=torch.long
        )
        for start in range(0, n, 96):
            stop = min(start + 96, n)
            rgb = self._images(images[start:stop])
            features[start:stop] = self._encode(rgb)
            features[n + start:n + stop] = self._encode(rgb.flip(-1))

        count = 2 * n
        feature_sum = torch.zeros(d, device=self.device)
        gram = torch.zeros((d, d), device=self.device)
        rhs = torch.zeros((d, c), device=self.device)
        class_counts = torch.bincount(targets, minlength=c).float()

        for start in range(0, count, 2048):
            stop = min(start + 2048, count)
            f = features[start:stop].float()
            feature_sum += f.sum(0)
            gram.addmm_(f.T, f)
            target_block = torch.zeros((len(f), c), device=self.device)
            target_block.scatter_(1, targets[start:stop, None], 1.0)
            rhs.addmm_(f.T, target_block)

        del features, targets
        mean = feature_sum / count
        prior = class_counts / count
        gram.addmm_(feature_sum[:, None], mean[None], beta=1.0, alpha=-1.0)
        rhs -= feature_sum[:, None] * prior[None]
        gram.diagonal().add_(max(self.ridge, 1e-4))

        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            raise RuntimeError("The regularized feature covariance was not positive definite.")
        self.weights = torch.cholesky_solve(rhs, factor)
        self.bias = prior - mean @ self.weights
        del gram, factor, rhs, feature_sum
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim != 4 or images.shape[1:] != (32, 32, 3):
            raise ValueError("Expected NHWC images with shape (N, 32, 32, 3).")
        if len(images) == 0:
            return np.empty(0, dtype=self.classes.dtype)

        result = []
        for start in range(0, len(images), 48):
            rgb = self._images(images[start:start + 48])
            batch = torch.cat((rgb, rgb.flip(-1)), dim=0)
            features = self._encode(batch)
            scores = features @ self.weights
            size = len(rgb)
            scores = 0.5 * (scores[:size] + scores[size:]) + self.bias
            result.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)]
