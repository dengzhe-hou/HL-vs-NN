import math
import numpy as np
import torch


class Classifier:
    def __init__(self, components=32, dims=24, ridge=1.0):
        self.components = int(components)
        self.dims = int(dims)
        self.ridge = float(ridge)

    def _images(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device)

    def _pixels(self, images):
        rgb = images.permute(0, 3, 1, 2).float() * (1.0 / 255.0)
        return torch.stack((
            rgb[:, 0] * 0.299 + rgb[:, 1] * 0.587 + rgb[:, 2] * 0.114,
            (rgb[:, 0] - rgb[:, 1]) * 0.70,
            (rgb[:, 2] - 0.5 * (rgb[:, 0] + rgb[:, 1])) * 0.70,
        ), dim=1)

    def _local(self, p, branch):
        if branch == 3:
            dx = (torch.cat((p[:, :, :, 1:], p[:, :, :, -1:]), 3)
                  - torch.cat((p[:, :, :, :1], p[:, :, :, :-1]), 3))
            dy = (torch.cat((p[:, :, 1:], p[:, :, -1:]), 2)
                  - torch.cat((p[:, :, :1], p[:, :, :-1]), 2))
            mag2 = dx.square() + dy.square()
            channel = mag2.argmax(1, keepdim=True)
            gx = dx.gather(1, channel)
            gy = dy.gather(1, channel)
            mag = (gx.square() + gy.square()).clamp_min(1e-10).sqrt()
            edges = (gx * self.cosines + gy * self.sines).abs()
            edges = (edges - 0.82 * mag).clamp_min_(0) * 5.0
            cells = torch.cat((edges, p), dim=1)
            cells = cells.reshape(len(p), 11, 16, 2, 16, 2).mean((3, 5))
            patches = cells.unfold(2, 4, 2).unfold(3, 4, 2)
        else:
            if branch == 2:
                p = p.reshape(len(p), 3, 16, 2, 16, 2).mean((3, 5))
            size = (6, 10, 6)[branch]
            stride = (2, 2, 1)[branch]
            patches = p.unfold(2, size, stride).unfold(3, size, stride)
        patches = patches.permute(0, 2, 3, 1, 4, 5).flatten(4)
        means = patches.mean(-1, keepdim=True)
        centered = patches - means
        scale = (centered.square().mean((-1, -2), keepdim=True) + 0.0016).rsqrt()
        appearance = (centered * scale).flatten(3)
        colors = means.flatten(3) * (5.0 if branch == 3 else 3.0)
        return torch.cat((appearance, colors), -1).flatten(1, 2)

    def _normalize(self, x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _learn(self, raw, branch):
        mean = raw.mean(0)
        centered = raw - mean
        covariance = centered.T @ centered / len(raw)
        values, vectors = torch.linalg.eigh(covariance)
        d = min(len(values), (64, 88, 64, 64)[branch])
        transform = vectors[:, -d:].flip((1,)).contiguous()
        values = values[-d:].flip((0,)).clamp_min(0)
        transform = transform * (values + 0.045).rsqrt()
        z = centered @ transform
        unit = self._normalize(z)
        count = min((384, 512, 384, 384)[branch], len(unit))
        perm = torch.randperm(len(unit), generator=self.generator, device=self.device)
        centers = unit[perm[:count]].contiguous()
        for step in range(18):
            subset = unit if step >= 14 else unit[
                torch.randint(len(unit), (min(32768, len(unit)),),
                              generator=self.generator, device=self.device)]
            totals = torch.zeros_like(centers)
            for batch in subset.split(8192):
                nearest = (batch @ centers.T).argmax(1)
                totals.index_add_(0, nearest, batch)
            centers = self._normalize(torch.where(
                totals.square().sum(1, keepdim=True) > 1e-9, totals, centers))
        fd = min(max(1, self.dims), d)
        f = z[:, :fd].contiguous()
        k = min(max(1, self.components), len(f))
        mu = f[perm[-k:]].clone()
        var = f.var(0, unbiased=False).clamp_min(0.03).expand_as(mu).clone()
        prior = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(18):
            coef = mu / var
            quadratic = -0.5 / var
            bias = prior.log() - 0.5 * (mu * coef + var.log()).sum(1)
            mass = torch.zeros_like(prior)
            first = torch.zeros_like(mu)
            second = torch.zeros_like(mu)
            for part in f.split(8192):
                sq = part.square()
                q = (part @ coef.T + sq @ quadratic.T + bias).softmax(-1)
                mass += q.sum(0)
                first += q.T @ part
                second += q.T @ sq
            denom = mass[:, None].clamp_min(1e-6)
            new_mu = first / denom
            active = mass[:, None] > 1.0
            var = torch.where(active, (second / denom - new_mu.square()).clamp_min(0.035), var)
            mu = torch.where(active, new_mu, mu)
            prior = mass.clamp_min(1.0)
            prior /= prior.sum()
        inv = var.rsqrt()
        return (mean, transform.contiguous(), centers.T.contiguous(), mu,
                inv, (mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                prior.log() - 0.5 * (mu.square() / var + var.log()).sum(1),
                prior.rsqrt())

    def _pool(self, side, grid):
        axis = torch.arange(side, device=self.device).float()
        axis = (axis + 0.5) / side
        centers = (torch.arange(grid, device=self.device).float() + 0.5) / grid
        weights = (1 - (axis[None] - centers[:, None]).abs() * grid).clamp_min(0)
        weights /= weights.sum(1, keepdim=True)
        return (weights[:, None, :, None] * weights[None, :, None, :]).reshape(
            grid * grid, side * side).contiguous()

    def _features(self, images):
        p = self._pixels(images)
        outputs = []
        for branch, model in enumerate(self.models):
            mean, transform, centers, mu, inv, coef, quad, bias, prior_scale = model
            z = (self._local(p, branch) - mean) @ transform
            similarity = self._normalize(z) @ centers
            response = (similarity - (0.23 if branch == 3 else 0.20)).clamp_min_(0)
            pool, coarse = self.pools[branch]
            pooled = (pool @ response.square()).clamp_min_(0).sqrt_()
            outputs.append(self._normalize(pooled.flatten(1)) * 0.40)

            f = z[:, :, :mu.shape[1]].contiguous()
            sq = f.square()
            q = (f @ coef + sq @ quad + bias).softmax(-1)
            regional = q[:, None] * coarse[None, :, :, None]
            moments = regional.transpose(2, 3) @ torch.cat((f, sq), -1)[:, None]
            first, second = moments.chunk(2, -1)
            mass = regional.sum(2)[..., None]
            residual = first - mass * mu
            v1 = residual * inv
            v2 = ((second - (first + residual) * mu) * inv.square() - mass) * 0.70710678
            fv = torch.cat((v1, v2), -1) * prior_scale[:, None]
            fv = fv.sign() * fv.abs().sqrt()
            outputs.append(self._normalize(fv.flatten(1)) * 0.30)
        return torch.cat(outputs, 1).to(self.storage_dtype)

    def _kernel(self, features):
        similarity = (features @ self.anchors.T).float().clamp_(-1, 1)
        return (similarity - 1).mul_(3.5).exp_()

    def _scores(self, images):
        pairs = torch.cat((images, images.flip((2,))), 0)
        scores = self._kernel(self._features(pairs)) @ self.weights
        original, mirrored = scores.chunk(2, 0)
        return original + mirrored

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.graph = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        y = y_train.detach().cpu().numpy() if isinstance(y_train, torch.Tensor) else y_train
        self.classes, labels = np.unique(np.asarray(y).reshape(-1), return_inverse=True)
        images = self._images(X_train)
        n = len(images)
        angles = torch.arange(8, device=self.device) * (math.pi / 8)
        self.cosines = angles.cos().view(1, 8, 1, 1)
        self.sines = angles.sin().view(1, 8, 1, 1)
        self.models = []
        self.pools = []
        for branch in range(4):
            collected = []
            ids = rng.permutation(n)[:min(6000, n)]
            for start in range(0, len(ids), 64):
                index = torch.as_tensor(ids[start:start + 64], device=self.device)
                loc = self._local(self._pixels(images[index]), branch)
                rows = torch.arange(len(index), device=self.device)[:, None]
                positions = torch.randint(loc.shape[1], (len(index), 20),
                                          generator=self.generator, device=self.device)
                collected.append(loc[rows, positions].flatten(0, 1))
            side = math.isqrt(loc.shape[1])
            self.models.append(self._learn(torch.cat(collected), branch))
            self.pools.append((self._pool(side, 3), self._pool(side, 2)))
            del collected

        anchor_ids = rng.permutation(n)[:min(16384, n)]
        m = len(anchor_ids)
        batch_size = 64
        for start in range(0, m, batch_size):
            index = torch.as_tensor(anchor_ids[start:start + batch_size], device=self.device)
            feats = self._features(images[index])
            if start == 0:
                self.anchors = torch.empty((m, feats.shape[1]), device=self.device,
                                           dtype=self.storage_dtype)
            self.anchors[start:start + len(index)] = feats

        targets = torch.as_tensor(labels, device=self.device, dtype=torch.long)
        target_matrix = torch.eye(len(self.classes), device=self.device)[targets]
        gram = torch.empty((m, m), device=self.device)
        penalty = max(0.0001, self.ridge) * 0.04
        for start in range(0, m, 256):
            gram[start:start + 256] = self._kernel(self.anchors[start:start + 256]) * penalty
        gram.diagonal().add_(0.02 * max(self.ridge, 0.1))
        rhs = torch.zeros((m, len(self.classes)), device=self.device)
        for start in range(0, n, 512):
            chunk = images[start:start + 512]
            target = target_matrix[start:start + len(chunk)]
            for mirror in (False, True):
                blocks = []
                for batch in chunk.split(batch_size):
                    feats = self._features(batch.flip((2,)) if mirror else batch)
                    blocks.append(self._kernel(feats))
                design = torch.cat(blocks)
                gram.addmm_(design.T, design)
                rhs.addmm_(design.T, target)
        # Factor in double precision to retain accuracy in the normal equations.
        gram64 = gram.double()
        del gram
        factor, info = torch.linalg.cholesky_ex(gram64)
        if info.item():
            gram64.diagonal().add_(max(0.1, 1e-5 * gram64.diagonal().mean().item()))
            factor = torch.linalg.cholesky(gram64)
        self.weights = torch.cholesky_solve(rhs.double(), factor).float()
        del factor, gram64
        if self.device.type == "cuda":
            self.static_image = images[:1].clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._scores(self.static_image)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.static_label = self._scores(self.static_image).argmax(1)
            self.graph.replay()
            torch.cuda.synchronize()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        images = self._images(X)
        if self.graph is None:
            labels = [self._scores(image).argmax(1) for image in images.split(1)]
            return self.classes[torch.cat(labels).cpu().numpy()]

        if len(images) == 1:
            self.static_image.copy_(images)
            self.graph.replay()
            return self.classes[self.static_label.cpu().numpy()]

        labels = torch.empty(len(images), dtype=self.static_label.dtype, device=self.device)
        for i in range(len(images)):
            self.static_image.copy_(images[i:i + 1])
            self.graph.replay()
            labels[i:i + 1].copy_(self.static_label)
        return self.classes[labels.cpu().numpy()]
