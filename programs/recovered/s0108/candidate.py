import math
import numpy as np
import torch


class Classifier:
    def _images(self, images):
        if isinstance(images, torch.Tensor):
            x = images.to(device=self.device, dtype=torch.float32)
        else:
            x = torch.as_tensor(np.ascontiguousarray(images), device=self.device).float()
        return x.mul_(1.0 / 255.0)

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _patches(self, images, spec):
        size, stride, kind = spec[:3]
        if kind == "gradient":
            dx = torch.cat((images[:, :, 1:2] - images[:, :, :1],
                            (images[:, :, 2:] - images[:, :, :-2]) * 0.5,
                            images[:, :, -1:] - images[:, :, -2:-1]), 2)
            dy = torch.cat((images[:, 1:2] - images[:, :1],
                            (images[:, 2:] - images[:, :-2]) * 0.5,
                            images[:, -1:] - images[:, -2:-1]), 1)
            best = (dx.square() + dy.square()).argmax(-1, keepdim=True)
            gx = dx.gather(-1, best)
            gy = dy.gather(-1, best)
            oriented = (gx * self.cosines + gy * self.sines).clamp_min_(0)
            oriented = oriented.square() / (gx.square() + gy.square() + 1e-6).sqrt()
            values = torch.cat((oriented, images * 0.25), -1)
            values = values.reshape(len(images), 16, 2, 16, 2, -1).mean((2, 4))
        else:
            values = images
        blocks = values.unfold(1, size, stride).unfold(2, size, stride)
        n, h, w = blocks.shape[:3]
        blocks = blocks.reshape(n, h * w, -1)
        centered = blocks - blocks.mean(-1, keepdim=True)
        eps = 0.00015 if kind == "gradient" else 0.001
        return centered * (centered.square().mean(-1, keepdim=True) + eps).rsqrt()

    def _sample(self, X, spec):
        indices = self.rng.permutation(len(X))[:min(4096, len(X))]
        parts = []
        for i in range(0, len(indices), 64):
            x = self._patches(self._images(X[indices[i:i + 64]]), spec)
            count = min(40, x.shape[1])
            locations = torch.randint(x.shape[1], (len(x), count),
                                      generator=self.gen, device=self.device)
            parts.append(x.gather(1, locations.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
                         .reshape(-1, x.shape[-1]))
        return torch.cat(parts)

    def _spherical_centers(self, x, k):
        k = min(len(x), k)
        centers = x[torch.randperm(len(x), device=self.device, generator=self.gen)[:k]]
        for _ in range(16):
            sums = torch.zeros_like(centers)
            for batch in x.split(8192):
                assignment = (batch.half() @ centers.T.half()).argmax(1)
                sums.index_add_(0, assignment, batch)
            empty = sums.square().sum(1) < 1e-8
            replacements = x[torch.randint(len(x), (k,), device=self.device, generator=self.gen)]
            centers = self._unit(torch.where(empty[:, None], replacements, sums))
        return centers

    @staticmethod
    def _mixture_constants(prior, mean, var):
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (mean.square() * inv + var.log()).sum(1)
        return (mean * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), bias

    def _mixture(self, x):
        k = min(32, len(x))
        mean = x[torch.randperm(len(x), generator=self.gen, device=self.device)[:k]]
        var = torch.ones_like(mean)
        prior = x.new_full((k,), 1.0 / k)
        for _ in range(24):
            a, b, bias = self._mixture_constants(prior, mean, var)
            mass = torch.zeros_like(prior)
            first = torch.zeros_like(mean)
            second = torch.zeros_like(mean)
            for part in x.split(8192):
                squared = part.square()
                q = (part @ a + squared @ b + bias).softmax(1)
                mass += q.sum(0)
                first += q.T @ part
                second += q.T @ squared
            denom = mass.clamp_min(1e-5)[:, None]
            mean = first / denom
            var = (second / denom - mean.square()).clamp_min_(0.055)
            prior = mass.clamp_min(1.0)
            prior /= prior.sum()
        return mean, var, prior, self._mixture_constants(prior, mean, var)

    def _pool(self, side, bins):
        points = (torch.arange(side, device=self.device) + 0.5) / side
        centers = (torch.arange(bins, device=self.device) + 0.5) / bins
        weights = torch.exp(-0.5 * ((points[None] - centers[:, None]) * bins / 0.63).square())
        weights /= weights.sum(1, keepdim=True)
        return (weights[:, None, :, None] * weights[None, :, None, :]).reshape(bins * bins, -1)

    def _learn(self, X, spec):
        sample = self._sample(X, spec)
        offset = sample.mean(0)
        sample -= offset
        cov = sample.T @ sample / len(sample)
        eig, vectors = torch.linalg.eigh(cov)
        dims = min(spec[4], len(eig))
        eig = eig.flip((0,))[:dims].clamp_min_(0)
        vectors = vectors.flip((1,))[:, :dims]
        projection = (vectors * (eig + 0.075).rsqrt()).contiguous()
        local = sample @ projection
        centers = self._spherical_centers(self._unit(local), spec[3])
        fd = min(20, dims)
        scale = local[:, :fd].square().mean(0).clamp_min_(1e-5).rsqrt()
        mixture = self._mixture(local[:, :fd] * scale)
        side = ((16 if spec[2] == "gradient" else 32) - spec[0]) // spec[1] + 1
        return (spec, offset, projection, centers.T.half().contiguous(), scale, mixture,
                self._pool(side, spec[5]), self._pool(side, 2))

    def _encode(self, images, model):
        spec, offset, projection, centers, scale, mixture, pool, fpool = model
        local = (self._patches(images, spec) - offset) @ projection
        similarities = (self._unit(local).half() @ centers).float()
        threshold = similarities.amax(-1, keepdim=True) * 0.46
        codes = (similarities - threshold).clamp_min_(0)
        appearance = (pool @ codes).clamp_min_(0).sqrt_()
        appearance = self._unit(self._unit(appearance).flatten(1))

        z = local[:, :, :len(scale)] * scale
        mean, var, prior, (a, b, bias) = mixture
        squared = z.square()
        q = (z @ a + squared @ b + bias).softmax(-1)
        weighted = (q[:, None] * fpool[None, :, :, None]).transpose(-1, -2)
        mass = weighted.sum(-1, keepdim=True)
        first = weighted @ z[:, None]
        second = weighted @ squared[:, None]
        residual = first - mass * mean
        energy = second - 2 * first * mean + mass * (mean.square() - var)
        first = residual * (prior[:, None] * var).rsqrt()
        second = energy * (2 * prior[:, None]).rsqrt() / var
        fv = torch.cat((first, second), -1).flatten(2)
        fv = fv.sign() * fv.abs().sqrt()
        fv = self._unit(self._unit(fv).flatten(1))
        return torch.cat((appearance * math.sqrt(0.75), fv * 0.5), 1).half()

    def _features(self, images):
        # Store both orientations so the nonlinear kernel can average over flips.
        paired = torch.cat((images, images.flip((2,))), 0)
        return [self._encode(paired, model).reshape(2, len(images), -1)
                for model in self.models]

    def _kernel(self, features):
        total = None
        for orientation in range(2):
            for reference in range(2):
                dot = None
                for weight, query, bank in zip(self.mix, features, self.banks):
                    term = (query[orientation] @ bank[reference].T).float()
                    if dot is None:
                        dot = term.mul_(weight)
                    else:
                        dot.add_(term, alpha=weight)
                value = (dot - 1).mul_(3.5).exp_().mul_(0.75)
                value.add_(dot.pow(3), alpha=0.25)
                if total is None:
                    total = value
                else:
                    total += value
        return total.mul_(0.25)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        angles = torch.arange(8, device=self.device) * (math.pi / 4)
        self.cosines = angles.cos()
        self.sines = angles.sin()
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        specs = [(6, 2, "rgb", 768, 64, 4),
                 (10, 2, "rgb", 768, 96, 3),
                 (5, 1, "gradient", 512, 72, 3)]
        self.mix = (0.36, 0.34, 0.30)
        self.models = [self._learn(X_train, spec) for spec in specs]
        n = len(labels)
        self.banks = []
        for i in range(0, n, 48):
            rows = self._features(self._images(X_train[i:i + 48]))
            if i == 0:
                self.banks = [torch.empty((2, n, row.shape[-1]), device=self.device,
                                          dtype=torch.float16) for row in rows]
            for row, bank in zip(rows, self.banks):
                bank[:, i:i + row.shape[1]].copy_(row)
        gram = torch.empty((n, n), device=self.device)
        for i in range(0, n, 256):
            gram[i:i + 256] = self._kernel([bank[:, i:i + 256] for bank in self.banks])
        gram.diagonal().add_(0.09)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1.0)
        self.bias = target.mean(0)
        target -= self.bias
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target, factor).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        result = []
        for i in range(len(X)):
            # Use identical matrix shapes for each image across all call sizes.
            features = self._features(self._images(X[i:i + 1]).contiguous())
            scores = self._kernel(features) @ self.alpha + self.bias
            result.append(scores.argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()]
