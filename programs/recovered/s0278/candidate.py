import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.graph = None

    @staticmethod
    def _normalize(x, floor=1e-8):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + floor)

    def _sample(self, x, count):
        if x.shape[0] <= count:
            return x
        indices = torch.randint(
            x.shape[0], (count,), device=self.device, generator=self.rng
        )
        return x.index_select(0, indices)

    def _pca(self, x, dims, power, regularization):
        x = x.float()
        mean = x.mean(0)
        x = x - mean
        covariance = torch.zeros(
            (x.shape[1], x.shape[1]), device=self.device, dtype=torch.float32
        )
        for i in range(0, len(x), 8192):
            z = x[i:i + 8192]
            covariance.addmm_(z.T, z)
        covariance.div_(max(1, len(x) - 1))
        values, vectors = torch.linalg.eigh(covariance)
        dims = min(dims, len(values))
        values = values[-dims:].flip(0).clamp_min_(0)
        vectors = vectors[:, -dims:].flip(1)
        floor = values.mean().clamp_min(1e-8) * regularization
        projection = vectors * (values + floor).pow(-power)[None, :]
        expected = (values * (values + floor).pow(-2 * power)).sum()
        scale = expected.clamp_min(1e-10).rsqrt()
        projection = projection * scale
        bias = -(mean @ projection)
        return projection.to(self.dtype).contiguous(), bias.contiguous()

    def _project(self, x, pca, floor):
        projection, bias = pca
        z = (x.to(self.dtype) @ projection).float()
        z.add_(bias)
        return self._normalize(z, floor).to(self.dtype)

    def _spherical_dictionary(self, x, count, iterations):
        x = self._sample(x, 131072)
        xf = self._normalize(x.float())
        xh = xf.to(self.dtype)
        indices = torch.randperm(
            len(x), device=self.device, generator=self.rng
        )[:count]
        centers = xf.index_select(0, indices).contiguous()

        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            sizes = torch.zeros(count, device=self.device)
            if iteration < 3 and len(x) > 49152:
                start = (iteration * 32768) % (len(x) - 32768)
                data = xh[start:start + 32768]
                original = xf[start:start + 32768]
            else:
                data = xh
                original = xf
            ct = centers.to(self.dtype).T.contiguous()
            for i in range(0, len(data), 8192):
                z = data[i:i + 8192]
                assignment = (z @ ct).argmax(1)
                sums.index_add_(0, assignment, original[i:i + 8192])
                sizes.index_add_(
                    0, assignment,
                    torch.ones(len(z), device=self.device)
                )
            new_centers = self._normalize(sums)
            centers = torch.where(
                (sizes > 0)[:, None], new_centers, centers
            )

        return centers.to(self.dtype).T.contiguous()

    def _temperature(self, x, centers, target):
        sample = self._sample(x, 8192)
        similarity = (sample @ centers).float()
        similarity.sub_(similarity.amax(1, keepdim=True))
        low, high = 0.5, 100.0
        for _ in range(12):
            middle = (low + high) * 0.5
            peak = torch.exp(similarity * middle).sum(1).reciprocal().mean()
            if peak.item() < target:
                low = middle
            else:
                high = middle
        return (low + high) * 0.5

    def _mixture(self, x, centers, temperature):
        similarities = x @ centers
        similarities.mul_(temperature)
        probabilities = torch.softmax(similarities, dim=-1)
        return probabilities.sqrt_()

    def _spatial_matrix(self, size, regions, sigma):
        axis = (torch.arange(size, device=self.device).float() + 0.5) / size
        centers = (
            torch.arange(regions, device=self.device).float() + 0.5
        ) / regions
        distance = (axis[None, :] - centers[:, None]) * regions / sigma
        weights = torch.exp(-0.5 * distance.square())
        weights.div_(weights.sum(1, keepdim=True))
        matrix = torch.einsum("ai,bj->abij", weights, weights)
        return matrix.reshape(regions * regions, size * size).to(self.dtype)

    def _downsample_matrix(self, size):
        out = size // 2
        axis = torch.arange(size, device=self.device).float()
        centers = 2 * torch.arange(out, device=self.device).float() + 0.5
        dist = (axis[None, :] - centers[:, None]).abs()
        weights = (2.0 - dist).clamp_min_(0)
        weights.div_(weights.sum(1, keepdim=True))
        matrix = torch.einsum("ai,bj->abij", weights, weights)
        return matrix.reshape(out * out, size * size).to(self.dtype)

    def _patch_indices(self, size, width):
        axis = torch.arange(size, device=self.device)
        offsets = torch.arange(width, device=self.device) - (width - 1) // 2
        positions = axis[:, None] + offsets[None, :]
        positions = positions.abs()
        positions = torch.where(
            positions >= size, 2 * size - 2 - positions, positions
        )
        return (
            positions[:, None, :, None] * size
            + positions[None, :, None, :]
        ).reshape(size * size, width * width).long().contiguous()

    def _patches(self, x, indices):
        b, _, channels = x.shape
        return x.index_select(1, indices.flatten()).reshape(
            b * indices.shape[0], indices.shape[1] * channels
        )

    def _sample_patches(self, x, indices, count):
        b, locations, channels = x.shape
        count = min(count, b * locations)
        rows = torch.randint(
            b * locations, (count,), device=self.device, generator=self.rng
        )
        image_ids = torch.div(rows, locations, rounding_mode="floor")
        local_ids = rows.remainder(locations)
        selected = indices.index_select(0, local_ids)
        selected = selected + image_ids[:, None] * locations
        return x.reshape(-1, channels).index_select(
            0, selected.flatten()
        ).reshape(count, -1)

    @staticmethod
    def _contrast(patches, channel_center):
        p = patches.float().reshape(len(patches), -1, 3)
        channel_mean = p.mean(1, keepdim=True)
        overall_mean = channel_mean.mean(2, keepdim=True)
        p = p - channel_center * channel_mean - (1.0 - channel_center) * overall_mean
        p = p.flatten(1)
        return p * torch.rsqrt(
            p.square().mean(1, keepdim=True) + 0.045 ** 2
        )

    def _build_views(self):
        views = []
        for shift_y, shift_x in (
            (0, 0), (-2, 0), (2, 0), (0, -2), (0, 2),
            (-2, -2), (-2, 2), (2, -2), (2, 2)
        ):
            views.append((1.0, shift_y, shift_x))
        views.extend([
            (0.875, 0, 0),
            (0.875, -1.5, -1.5),
            (0.875, 1.5, 1.5),
            (0.875, -1.5, 1.5),
            (0.875, 1.5, -1.5),
            (1.10, 0, 0),
        ])

        axis = torch.arange(32, device=self.device).float()

        def interpolation(scale, offset):
            q = (axis - 15.5) * scale + 15.5 + offset
            q = q.abs()
            q = torch.where(q > 31, 62 - q, q)
            return (1.0 - (q[:, None] - axis[None, :]).abs()).clamp_min(0)

        vertical = []
        horizontal = []
        for scale, dy, dx in views:
            vy = interpolation(scale, dy)
            hx = interpolation(scale, dx)
            vertical.extend([vy, vy])
            horizontal.extend([hx, hx.flip(0)])

        self.view_y = torch.stack(vertical).to(self.dtype)
        self.view_x = torch.stack(horizontal).to(self.dtype)
        self.num_views = len(vertical)
        view_weights = torch.ones(self.num_views, device=self.device)
        view_weights[:2] = 2.0
        view_weights[2:10] = 1.3
        view_weights[18:] = 0.75
        self.view_weights = view_weights / view_weights.sum()

    def _augment(self, images):
        b = len(images)
        rgb = images.to(self.dtype).permute(0, 3, 1, 2)
        rgb = rgb * (1.0 / 255.0)
        x = torch.matmul(
            self.view_y[None, :, None], rgb[:, None]
        )
        x = torch.matmul(x, self.view_x.transpose(1, 2)[None, :, None])
        return x.permute(0, 1, 3, 4, 2).reshape(
            b * self.num_views, 1024, 3
        ).contiguous()

    def _training_sample(self, images, count):
        indices = torch.randint(
            len(images), (count,), device=self.device, generator=self.rng
        )
        views = torch.randint(
            self.num_views, (count,), device=self.device, generator=self.rng
        )
        x = images.index_select(0, indices).to(self.dtype)
        x = x.permute(0, 3, 1, 2) * (1.0 / 255.0)
        ymat = self.view_y.index_select(0, views)
        xmat = self.view_x.index_select(0, views)
        x = torch.matmul(ymat[:, None], x)
        x = torch.matmul(x, xmat.transpose(1, 2)[:, None])
        return x.permute(0, 2, 3, 1).reshape(count, 1024, 3).contiguous()

    def _fit_first(self, images, config):
        width, center, whitening = config[:3]
        indices = self._patch_indices(32, width)
        sample = self._sample_patches(images, indices, 180224)
        sample = self._contrast(sample, center)
        pca = self._pca(sample, min(48, sample.shape[1] - 1), whitening, 0.035)
        descriptors = self._project(sample, pca, 0.025)
        centers = self._spherical_dictionary(descriptors, 256, 18)
        temperature = self._temperature(descriptors, centers, 0.34)
        return {
            "indices": indices,
            "center": center,
            "pca": pca,
            "centers": centers,
            "temperature": temperature,
            "pool": self._downsample_matrix(32),
        }

    def _first_map(self, images, stage):
        b = len(images)
        patches = self._patches(images, stage["indices"])
        patches = self._contrast(patches, stage["center"])
        z = self._project(patches, stage["pca"], 0.025)
        q = self._mixture(z, stage["centers"], stage["temperature"])
        q = q.reshape(b, 1024, -1)
        z = z.reshape(b, 1024, -1)
        pooled = stage["pool"] @ q
        linear = stage["pool"] @ z
        colors = stage["pool"] @ images
        colors = (colors - 0.48) * 0.67
        return torch.cat((pooled, linear * 0.32, colors), dim=2)

    def _fit_fisher(self, descriptors, count, dims):
        centers = self._spherical_dictionary(descriptors, count, 20)
        temperature = self._temperature(descriptors, centers, 0.52)
        sample = self._sample(descriptors, 131072)
        q = self._mixture(sample, centers, temperature).float()
        z = sample[:, :dims].float()
        mass = q.sum(0).clamp_min(1e-6)
        mean = (q.T @ z) / mass[:, None]
        variance = (q.T @ z.square()) / mass[:, None] - mean.square()
        variance = variance.clamp_min_(0)
        variance = 0.65 * variance + 0.35 * variance.mean(0, keepdim=True)
        scale = (variance + 0.15 * variance.mean().clamp_min(1e-8)).rsqrt()
        scale = scale / math.sqrt(dims)
        prior = mass / mass.sum()
        prior_scale = (prior * count + 0.1).pow(-0.25)
        return {
            "centers": centers,
            "temperature": temperature,
            "mean": mean,
            "scale": scale,
            "prior_scale": prior_scale,
            "dims": dims,
            "count": count,
        }

    def _fit_stage(self, maps, size, width, params, whitening, next_stage):
        dims, count, residual_dims, regions, hist_regions = params
        indices = self._patch_indices(size, width)
        sample = self._sample_patches(maps, indices, 114688)
        pca = self._pca(sample, dims, whitening, 0.065)
        descriptors = self._project(sample, pca, 0.045)
        del sample

        fisher = self._fit_fisher(descriptors, count, residual_dims)
        centers = self._spherical_dictionary(descriptors, 1024, 16)
        temperature = self._temperature(descriptors, centers, 0.25)
        stage = {
            "size": size,
            "indices": indices,
            "pca": pca,
            "fisher": fisher,
            "centers": centers,
            "temperature": temperature,
            "spatial": self._spatial_matrix(size, regions, 0.72),
            "hist_spatial": self._spatial_matrix(size, hist_regions, 0.78),
            "fisher_dim": regions * regions * count * (residual_dims + 1),
            "hist_dim": hist_regions * hist_regions * 1024,
        }

        if next_stage:
            sample = self._sample(descriptors, 98304)
            q = self._mixture(sample, centers, temperature)
            joint = torch.cat((q, sample * 0.48), dim=1)
            projection, bias = self._pca(joint, 288, 0.075, 0.08)
            stage["compression"] = (projection, bias)
            stage["pool"] = self._downsample_matrix(size)
        return stage

    def _stage_descriptors(self, maps, stage):
        patches = self._patches(maps, stage["indices"])
        return self._project(patches, stage["pca"], 0.045)

    def _next_map(self, z, q, b, stage):
        n = stage["size"] ** 2
        q = q.reshape(b, n, -1)
        z = z.reshape(b, n, -1)
        pooled_q = stage["pool"] @ q
        pooled_z = stage["pool"] @ z
        joint = torch.cat((pooled_q, pooled_z * 0.48), dim=-1)
        projection, bias = stage["compression"]
        result = (joint @ projection).float()
        result.add_(bias)
        return result.to(self.dtype)

    def _advance_training_maps(self, maps, stage):
        output = []
        for i in range(0, len(maps), 96):
            batch = maps[i:i + 96]
            z = self._stage_descriptors(batch, stage)
            q = self._mixture(z, stage["centers"], stage["temperature"])
            output.append(self._next_map(z, q, len(batch), stage))
        return torch.cat(output, dim=0)

    def _fit_pipeline(self, images, config):
        sample = self._training_sample(images, min(4096, len(images)))
        first = self._fit_first(sample, config)
        maps = torch.cat(
            [self._first_map(sample[i:i + 64], first)
             for i in range(0, len(sample), 64)],
            dim=0,
        )
        del sample

        stages = []
        shapes = (
            (192, 32, 48, 4, 3),
            (224, 48, 64, 3, 2),
            (256, 32, 96, 2, 1),
        )
        for level, size in enumerate((16, 8, 4)):
            stage = self._fit_stage(
                maps, size, config[3][level], shapes[level],
                config[4][level], level < 2
            )
            stages.append(stage)
            if level < 2:
                maps = self._advance_training_maps(maps, stage)
        return {"first": first, "stages": stages}

    def _fisher_vector(self, z, b, stage):
        model = stage["fisher"]
        n = stage["size"] ** 2
        count = model["count"]
        dims = model["dims"]
        spatial = stage["spatial"]
        regions = spatial.shape[0]
        q = self._mixture(z, model["centers"], model["temperature"])
        q = q.reshape(b, n, count)
        weighted = q[:, None, :, :] * spatial[None, :, :, None]
        weighted = weighted.permute(0, 1, 3, 2).reshape(
            b, regions * count, n
        )
        local = z[:, :dims].reshape(b, n, dims)
        first = torch.bmm(weighted, local).float()
        first = first.reshape(b, regions, count, dims)
        mass = weighted.sum(-1, dtype=torch.float32).reshape(
            b, regions, count, 1
        )
        first.sub_(mass * model["mean"][None, None])
        first.mul_(model["scale"][None, None])
        features = torch.cat((first, mass * 0.22), dim=-1)
        features.mul_(model["prior_scale"][None, None, :, None])
        features = features.sign() * features.abs().pow(0.65)
        features = features.flatten(2)
        features = self._normalize(features, 1e-8)
        return features.flatten(1)

    def _average_views(self, features, b):
        features = features.reshape(b, self.num_views, -1)
        return (
            features * self.view_weights[None, :, None]
        ).sum(1)

    def _encode_pipeline(self, augmented, b, pipeline):
        maps = self._first_map(augmented, pipeline["first"])
        results = []
        for level, stage in enumerate(pipeline["stages"]):
            batch = len(maps)
            z = self._stage_descriptors(maps, stage)
            fisher = self._fisher_vector(z, batch, stage)
            fisher = self._average_views(fisher, b)
            q = self._mixture(z, stage["centers"], stage["temperature"])
            pooled = stage["hist_spatial"] @ q.reshape(batch, -1, 1024)
            pooled = pooled.float().clamp_min_(0).pow_(0.8)
            hist = self._normalize(pooled).flatten(1)
            hist = self._average_views(hist, b)
            results.append((fisher, hist))
            if level < 2:
                maps = self._next_map(z, q, batch, stage)
        return results

    def _training_features(self, images, pipeline):
        n = len(images)
        blocks = []
        for stage in pipeline["stages"]:
            blocks.append([
                torch.empty(
                    (n, stage["fisher_dim"]), device=self.device, dtype=self.dtype
                ),
                torch.empty(
                    (n, stage["hist_dim"]), device=self.device, dtype=self.dtype
                )
            ])

        batch_size = 8 if self.device.type == "cuda" else 2
        for start in range(0, n, batch_size):
            batch = images[start:start + batch_size]
            augmented = self._augment(batch)
            encoded = self._encode_pipeline(augmented, len(batch), pipeline)
            for level, pair in enumerate(encoded):
                for kind, features in enumerate(pair):
                    blocks[level][kind][start:start + len(batch)].copy_(features)
        return blocks

    def _center_training_block(self, x):
        mean = x.mean(0, dtype=torch.float32)
        for i in range(0, len(x), 1024):
            local = x[i:i + 1024].float() - mean
            local = self._normalize(local, 1e-7)
            x[i:i + 1024].copy_(local)
        return mean

    def _kernel_add(self, gram, x, weight, nonlinear):
        n = len(x)
        tile = 2048
        for start in range(0, n, tile):
            stop = min(n, start + tile)
            left = x[start:stop]
            if self.device.type == "cuda":
                k = torch.mm(left, x.T, out_dtype=torch.float32)
            else:
                k = left @ x.T
            if nonlinear:
                k = k * (0.68 + k * (0.24 + 0.08 * k))
            gram[start:stop].add_(k, alpha=weight)
            del k

    def _linear_weights(self, x, alpha):
        result = torch.empty(
            (x.shape[1], alpha.shape[1]), device=self.device, dtype=torch.float32
        )
        for j in range(0, x.shape[1], 1024):
            local = x[:, j:j + 1024].to(self.device).float()
            result[j:j + local.shape[1]] = local.T @ alpha
            del local
        return result.contiguous()

    def _solve(self, gram, targets):
        n = len(gram)
        tile = 2048
        for i in range(0, n, tile):
            end = min(i + tile, n)
            diagonal = gram[i:end, i:end]
            diagonal.copy_((diagonal + diagonal.T) * 0.5)
            for j in range(0, i, tile):
                right = min(j + tile, n)
                block = gram[i:end, j:right]
                opposite = gram[j:right, i:end]
                averaged = (block + opposite.T) * 0.5
                block.copy_(averaged)
                opposite.copy_(averaged.T)

        gram.diagonal().add_(0.035)
        factor = torch.linalg.cholesky(gram)
        intermediate = torch.linalg.solve_triangular(
            factor, targets, upper=False
        )
        alpha = torch.linalg.solve_triangular(
            factor.T, intermediate, upper=True
        )
        return alpha

    def _scores(self, images):
        b = len(images)
        augmented = self._augment(images)
        scores = self.prior[None, :].expand(b, -1).clone()
        for pipeline in self.pipelines:
            encoded = self._encode_pipeline(augmented, b, pipeline)
            for stage, pair in zip(pipeline["stages"], encoded):
                fisher, hist = pair
                fisher = self._normalize(fisher - stage["fisher_mean"], 1e-7)
                scores.addmm_(fisher, stage["weights"])
                hist = self._normalize(hist - stage["hist_mean"], 1e-7)
                similarity = (
                    hist.to(self.dtype) @ stage["hist_bank"].T
                ).float()
                similarity = similarity * (
                    0.68 + similarity * (0.24 + 0.08 * similarity)
                )
                scores.addmm_(
                    similarity, self.alpha, alpha=stage["hist_weight"]
                )
        return scores

    def _prepare_graph(self):
        self.static_input = torch.zeros(
            (1, 32, 32, 3), dtype=torch.uint8, device=self.device
        )
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._scores(self.static_input)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.static_prediction = self._scores(self.static_input).argmax(1)
        self.graph.replay()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.pipelines = []
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(seed))
        self.classes, labels = np.unique(
            np.asarray(y_train).reshape(-1), return_inverse=True
        )
        images = torch.as_tensor(
            np.ascontiguousarray(X_train), device=self.device, dtype=torch.uint8
        )
        labels = torch.as_tensor(
            labels, device=self.device, dtype=torch.long
        )
        n = len(images)
        targets = torch.zeros(
            (n, len(self.classes)), device=self.device, dtype=torch.float32
        )
        targets.scatter_(1, labels[:, None], 1.0)
        self.prior = targets.mean(0)
        targets.sub_(self.prior)
        self._build_views()

        configs = (
            (3, 0.20, 0.43, (3, 3, 3), (0.24, 0.22, 0.20)),
            (5, 0.10, 0.38, (3, 3, 2), (0.21, 0.24, 0.25)),
            (4, 0.65, 0.47, (4, 2, 3), (0.30, 0.27, 0.23)),
        )

        for config in configs:
            self.pipelines.append(self._fit_pipeline(images, config))

        del labels
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        gram = torch.zeros((n, n), device=self.device, dtype=torch.float32)
        fisher_weights = (0.185, 0.285, 0.205)
        hist_weights = (0.085, 0.135, 0.105)
        all_blocks = []

        for pipeline_index, pipeline in enumerate(self.pipelines):
            blocks = self._training_features(images, pipeline)
            for level, (stage, pair) in enumerate(
                zip(pipeline["stages"], blocks)
            ):
                stage["fisher_mean"] = self._center_training_block(pair[0])
                stage["hist_mean"] = self._center_training_block(pair[1])

                fw = fisher_weights[level] / len(configs)
                hw = hist_weights[level] / len(configs)
                stage["fisher_weight"] = fw
                stage["hist_weight"] = hw

                self._kernel_add(gram, pair[0], fw, False)
                self._kernel_add(gram, pair[1], hw, True)

                if (
                    self.device.type == "cuda"
                    and pipeline_index < len(self.pipelines) - 1
                ):
                    pair[0] = pair[0].cpu()

            all_blocks.append(blocks)

        del images, blocks, pair
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        self.alpha = self._solve(gram, targets).contiguous()
        del gram, targets

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        for pipeline, blocks in zip(self.pipelines, all_blocks):
            for stage, pair in zip(pipeline["stages"], blocks):
                stage["weights"] = self._linear_weights(
                    pair[0], self.alpha
                ).mul_(stage["fisher_weight"])
                stage["hist_bank"] = pair[1]
                pair[0] = None

        del all_blocks, blocks, pair
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            self._prepare_graph()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        if self.graph is not None:
            if len(X) == 1:
                self.static_input.copy_(
                    torch.from_numpy(np.ascontiguousarray(X))
                )
                self.graph.replay()
                index = self.static_prediction.item()
                return self.classes[np.asarray([index], dtype=np.int64)]
            result = torch.empty(len(X), device=self.device, dtype=torch.long)
            for start in range(0, len(X), 128):
                batch = torch.as_tensor(
                    np.ascontiguousarray(X[start:start + 128]),
                    device=self.device, dtype=torch.uint8
                )
                for i in range(len(batch)):
                    self.static_input.copy_(batch[i:i + 1])
                    self.graph.replay()
                    result[start + i:start + i + 1].copy_(self.static_prediction)
            return self.classes[result.cpu().numpy()]
        result = []
        for i in range(len(X)):
            image = torch.as_tensor(
                np.ascontiguousarray(X[i:i + 1]),
                dtype=torch.uint8, device=self.device
            )
            result.append(self._scores(image).argmax(1).item())
        return self.classes[np.asarray(result, dtype=np.int64)]
