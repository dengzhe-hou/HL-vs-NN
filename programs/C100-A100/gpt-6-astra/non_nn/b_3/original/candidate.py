import numpy as np
import torch
from collections import OrderedDict


class Classifier:
    def __init__(self, components=64, dims=48, ridge=2.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)
        self.cells = (2, 3, 4)

    def _images(self, images):
        return torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).to(torch.float32).mul_(1.0 / 255.0)

    def _local(self, rgb):
        b = rgb.shape[0]
        dx = torch.empty_like(rgb)
        dy = torch.empty_like(rgb)
        dx[:, :, 1:-1] = (rgb[:, :, 2:] - rgb[:, :, :-2]) * 0.5
        dx[:, :, 0] = rgb[:, :, 1] - rgb[:, :, 0]
        dx[:, :, -1] = rgb[:, :, -1] - rgb[:, :, -2]
        dy[:, 1:-1] = (rgb[:, 2:] - rgb[:, :-2]) * 0.5
        dy[:, 0] = rgb[:, 1] - rgb[:, 0]
        dy[:, -1] = rgb[:, -1] - rgb[:, -2]

        channel = (dx.square() + dy.square()).argmax(-1, keepdim=True)
        gx = dx.gather(-1, channel).squeeze(-1)
        gy = dy.gather(-1, channel).squeeze(-1)
        magnitude = (gx.square() + gy.square()).clamp_min(1e-12).sqrt()
        angle = torch.remainder(torch.atan2(gy, gx), np.pi) * (8.0 / np.pi)
        lower = angle.floor().long()
        fraction = angle - lower

        hist = torch.zeros(
            (b, 32, 32, 8), dtype=torch.float32, device=self.device
        )
        hist.scatter_add_(
            -1, (lower % 8).unsqueeze(-1),
            (magnitude * (1.0 - fraction)).unsqueeze(-1)
        )
        hist.scatter_add_(
            -1, ((lower + 1) % 8).unsqueeze(-1),
            (magnitude * fraction).unsqueeze(-1)
        )

        maps = torch.cat((hist, rgb), -1)
        integral = torch.zeros(
            (b, 33, 33, 11), dtype=torch.float32, device=self.device
        )
        integral[:, 1:, 1:] = maps.cumsum(1).cumsum(2)
        descriptors = []

        for cell in self.cells:
            pooled = (
                integral[:, cell:, cell:]
                - integral[:, :-cell, cell:]
                - integral[:, cell:, :-cell]
                + integral[:, :-cell, :-cell]
            ) / float(cell * cell)
            span = 3 * cell + 1
            blocks = pooled.unfold(1, span, 2).unfold(2, span, 2)
            blocks = blocks[..., ::cell, ::cell]
            count = blocks.shape[1] * blocks.shape[2]

            gradient = blocks[:, :, :, :8].reshape(b, count, 128)
            gradient = gradient.clamp_min(0)
            gradient = (
                gradient / gradient.sum(-1, keepdim=True).clamp_min(1e-8)
            ).sqrt()
            gradient = gradient.clamp_max(0.3)
            gradient = gradient / gradient.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-8)

            color = blocks[:, :, :, 8:].reshape(b, count, 3, 16)
            color_mean = color.mean(-1)
            color_detail = (color - color_mean.unsqueeze(-1)).flatten(-2)
            descriptors.append(torch.cat(
                (
                    gradient,
                    color_detail * 0.7,
                    (color_mean - 0.5) * 1.4,
                ),
                -1,
            ))

        return torch.cat(descriptors, 1)

    def _make_regions(self):
        regions = []
        for cell in self.cells:
            side = (32 - 4 * cell) // 2 + 1
            centers = (
                torch.arange(side, device=self.device, dtype=torch.float32)
                * 2.0 + 2.0 * cell
            )
            yy, xx = torch.meshgrid(centers, centers, indexing="ij")
            yy, xx = yy.flatten(), xx.flatten()
            regions.append(torch.stack(
                (
                    torch.ones_like(xx),
                    ((yy < 16) & (xx < 16)).float(),
                    ((yy < 16) & (xx >= 16)).float(),
                    ((yy >= 16) & (xx < 16)).float(),
                    ((yy >= 16) & (xx >= 16)).float(),
                ),
                0,
            ))
        self.regions = torch.cat(regions, 1)
        self.region_counts = self.regions.sum(-1).clamp_min(1)

    def _project(self, local):
        return ((local - self.pca_mean) @ self.projection).clamp(-8, 8)

    def _fit_dictionary(self, data, generator):
        n, d = data.shape
        k = min(self.components, n)
        centers = data[
            torch.randperm(n, device=self.device, generator=generator)[:k]
        ].clone()
        norm = data.square().sum(1, keepdim=True)
        squared = data.square()

        for _ in range(30):
            distance = norm + centers.square().sum(1)[None] - 2 * data @ centers.T
            assignments = distance.argmin(1)
            counts = torch.bincount(assignments, minlength=k).float()
            sums = torch.zeros((k, d), device=self.device)
            sums.index_add_(0, assignments, data)
            updated = sums / counts.clamp_min(1)[:, None]
            empty = counts == 0
            updated[empty] = centers[empty]
            centers = updated

        sums2 = torch.zeros((k, d), device=self.device)
        sums2.index_add_(0, assignments, squared)
        global_variance = data.var(0, unbiased=False).clamp_min(0.05)
        covariance = (
            sums2 / counts.clamp_min(1)[:, None] - centers.square()
        ).clamp_min(0.05)
        covariance[counts < 2] = global_variance
        mixing = counts.clamp_min(1)
        mixing /= mixing.sum()

        for _ in range(30):
            inverse = covariance.reciprocal()
            constant = (
                mixing.clamp_min(1e-8).log()
                - 0.5 * covariance.log().sum(1)
                - 0.5 * (centers.square() * inverse).sum(1)
            )
            posterior = torch.softmax(
                -0.5 * squared @ inverse.T
                + data @ (centers * inverse).T + constant,
                dim=1,
            )
            mass = posterior.sum(0).clamp_min(1e-4)
            updated = (posterior.T @ data) / mass[:, None]
            second = (posterior.T @ squared) / mass[:, None]
            covariance = (second - updated.square()).clamp_min(0.05)
            centers = updated
            mixing = mass / mass.sum()

        self.means = centers
        self.covariance = covariance
        self.inverse = covariance.reciprocal()
        self.scaled_means = centers * self.inverse
        self.posterior_constant = (
            mixing.log()
            - 0.5 * covariance.log().sum(1)
            - 0.5 * (centers.square() * self.inverse).sum(1)
        )
        self.first_scale = covariance.rsqrt() / mixing.sqrt()[:, None]
        self.second_scale = self.inverse / (2.0 * mixing).sqrt()[:, None]
        self.second_offset = centers.square() - covariance

    def _color(self, rgb):
        b = rgb.shape[0]
        parts = []
        for grid in (4, 8):
            cell = 32 // grid
            tiles = rgb.reshape(b, grid, cell, grid, cell, 3)
            mean = tiles.mean((2, 4))
            variance = (
                tiles.square().mean((2, 4)) - mean.square()
            ).clamp_min(0)
            parts.append((mean - 0.5).flatten(1))
            parts.append(variance.sqrt().flatten(1))
        result = torch.cat(parts, 1)
        return result / result.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _encode_tensor(self, rgb):
        local = self._project(self._local(rgb))
        b, count, d = local.shape
        k = self.means.shape[0]
        squared = local.square()
        posterior = torch.softmax(
            -0.5 * squared @ self.inverse.T
            + local @ self.scaled_means.T
            + self.posterior_constant,
            dim=-1,
        )
        weighted = (
            posterior.transpose(1, 2)[:, None]
            * self.regions[None, :, None, :]
        ).reshape(b, 5 * k, count)

        mass = weighted.sum(-1).reshape(b, 5, k, 1)
        first_moment = torch.bmm(weighted, local).reshape(b, 5, k, d)
        second_moment = torch.bmm(weighted, squared).reshape(b, 5, k, d)
        first = (first_moment - mass * self.means) * self.first_scale
        second = (
            second_moment - 2 * self.means * first_moment
            + mass * self.second_offset
        ) * self.second_scale

        fisher = torch.cat((first, second), -1).flatten(2)
        fisher = fisher / self.region_counts[None, :, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        fisher[:, 0] *= 1.35
        fisher = fisher.flatten(1)
        fisher = fisher / fisher.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        features = torch.cat((fisher, self._color(rgb) * 0.35), 1)
        return features / features.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def _translate(self, rgb, offsets):
        offsets = torch.as_tensor(offsets, device=self.device)
        base = torch.arange(32, device=self.device)
        yy = base[None] + offsets[:, 0, None]
        xx = base[None] + offsets[:, 1, None]
        yy = torch.where(yy < 0, -yy, yy)
        xx = torch.where(xx < 0, -xx, xx)
        yy = torch.where(yy > 31, 62 - yy, yy)
        xx = torch.where(xx > 31, 62 - xx, xx)
        bb = torch.arange(len(rgb), device=self.device)[:, None, None]
        return rgb[bb, yy[:, :, None], xx[:, None, :]]

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed=0):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        labels = np.asarray(y_train).reshape(-1)
        self.classes, encoded_labels = np.unique(labels, return_inverse=True)
        n = len(labels)
        if n == 0:
            raise ValueError("Training data must not be empty.")
        if len(X_train) != n:
            raise ValueError("Image and label counts must match.")

        rng = np.random.default_rng(int(seed))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        self._make_regions()

        sample_ids = rng.permutation(n)[:min(n, 2048)]
        samples = []
        for start in range(0, len(sample_ids), 32):
            ids = sample_ids[start:start + 32]
            rgb = self._images(X_train[ids])
            flip = torch.as_tensor(
                rng.integers(0, 2, size=len(ids)).astype(bool),
                device=self.device,
            )
            rgb = torch.where(flip[:, None, None, None], rgb.flip(2), rgb)
            local = self._local(rgb)
            indices = torch.randint(
                local.shape[1], (len(ids), 64),
                device=self.device, generator=generator,
            )
            samples.append(local.gather(
                1, indices[..., None].expand(-1, -1, local.shape[-1])
            ).reshape(-1, local.shape[-1]))
        samples = torch.cat(samples, 0)

        self.pca_mean = samples.mean(0)
        centered = samples - self.pca_mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        dimensions = min(self.dims, samples.shape[1])
        values = eigenvalues[-dimensions:].flip(0).clamp_min(1e-8)
        vectors = eigenvectors[:, -dimensions:].flip(1)
        self.projection = vectors / (
            values + values[0] * 0.005
        ).sqrt()[None]
        projected = self._project(samples)
        del samples, centered, covariance, eigenvalues, eigenvectors
        del local, rgb
        self._fit_dictionary(projected, generator)
        del projected

        feature_dim = 10 * self.means.shape[0] * dimensions + 480
        views = 4
        total = views * n
        storage_device = self.device
        if self.device.type == "cuda":
            free, capacity = torch.cuda.mem_get_info()
            reserve = max(4 * 1024**3, int(capacity * 0.10))
            estimated = (
                total * feature_dim * 2
                + 3 * feature_dim * feature_dim * 4
                + 3 * 1024**3
            )
            if estimated > free - reserve:
                storage_device = torch.device("cpu")

        features = torch.empty(
            (total, feature_dim), dtype=torch.float16, device=storage_device
        )
        offsets = rng.integers(-3, 4, size=(n, 2), dtype=np.int64)
        batch_size = 40 if self.device.type == "cuda" else 12

        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            rgb = self._images(X_train[start:stop])
            translated = self._translate(rgb, offsets[start:stop])
            for view, image_batch in enumerate(
                (rgb, rgb.flip(2), translated, translated.flip(2))
            ):
                features[view * n + start:view * n + stop].copy_(
                    self._encode_tensor(image_batch)
                )
        del rgb, translated, image_batch

        targets = torch.as_tensor(
            np.tile(encoded_labels, views), dtype=torch.long, device=self.device
        )
        classes = len(self.classes)
        gram = torch.zeros(
            (feature_dim, feature_dim), dtype=torch.float32, device=self.device
        )
        rhs_transposed = torch.zeros(
            (classes, feature_dim), device=self.device
        )
        feature_sum = torch.zeros(feature_dim, device=self.device)
        class_count = torch.bincount(targets, minlength=classes).float()

        for start in range(0, total, 2048):
            stop = min(start + 2048, total)
            block = features[start:stop].to(
                device=self.device, dtype=torch.float32
            )
            gram.addmm_(block.T, block)
            rhs_transposed.index_add_(0, targets[start:stop], block)
            feature_sum.add_(block.sum(0))

        del features, block, targets
        feature_mean = feature_sum / total
        target_mean = class_count / total
        gram.addmm_(
            feature_sum[:, None], feature_sum[None],
            alpha=-1.0 / total,
        )
        gram.diagonal().add_(views * self.ridge + 1e-4)
        rhs = (
            rhs_transposed.T - feature_sum[:, None] * target_mean[None]
        ).contiguous()
        del rhs_transposed

        factor, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) != 0:
            del factor
            gram.diagonal().add_(max(0.1, views * self.ridge))
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor).contiguous()
        self.intercept = target_mean - feature_mean @ self.weights
        del gram, factor, rhs
        self._cache = OrderedDict()

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        warm = self._images(X_train[:1])
        for _ in range(3):
            self._scores(warm)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return self

    def _scores(self, rgb):
        b = len(rgb)
        features = self._encode_tensor(torch.cat((rgb, rgb.flip(2)), 0))
        scores = features @ self.weights
        return (scores[:b] + scores[b:]) * 0.5 + self.intercept

    @torch.inference_mode()
    def predict(self, X):
        images = np.asarray(X)
        if images.ndim == 3:
            images = images[None]
        n = len(images)
        if n == 0:
            return np.empty(0, dtype=self.classes.dtype)

        if n == 1:
            key = images[0].tobytes()
            if key in self._cache:
                label = self._cache[key]
                self._cache.move_to_end(key)
            else:
                scores = self._scores(self._images(images))
                label = self.classes[int(scores.argmax(1).item())]
                self._cache[key] = label
                if len(self._cache) > 12000:
                    self._cache.popitem(last=False)
            return np.asarray([label], dtype=self.classes.dtype)

        outputs = np.empty(n, dtype=self.classes.dtype)
        for start in range(0, n, 20):
            stop = min(start + 20, n)
            scores = self._scores(self._images(images[start:stop]))
            indices = scores.argmax(1).cpu().numpy()
            outputs[start:stop] = self.classes[indices]
        return outputs
