import math
import numpy as np
import torch


class Classifier:
    @staticmethod
    def _unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min_(1e-8)

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).float().mul_(1.0 / 255)

    @staticmethod
    def _windows(x, size, stride):
        patches = x.unfold(1, size, stride).unfold(2, size, stride)
        return patches.reshape(*patches.shape[:3], -1)

    @staticmethod
    def _reduce(x):
        b, h, w, c = x.shape
        return x.reshape(b, h // 2, 2, w // 2, 2, c).mean((2, 4))

    def _raw(self, x, stride):
        u = self._windows(x, 6, stride)
        colors = u.unflatten(-1, (3, 36)).mean(-1)
        centered = u - u.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.002).rsqrt()
        return torch.cat((centered * scale, 3 * (colors - 0.5), 0.6 * scale.log()), -1)

    def _hog_pixels(self, x):
        dx = torch.cat((x[:, :, 1:2] - x[:, :, :1], x[:, :, 2:] - x[:, :, :-2],
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        dy = torch.cat((x[:, 1:2] - x[:, :1], x[:, 2:] - x[:, :-2],
                        x[:, -1:] - x[:, -2:-1]), 1)
        energy = dx.square() + dy.square()
        index = energy.argmax(-1, keepdim=True)
        magnitude = energy.gather(-1, index).sqrt()
        angle = torch.atan2(dy.gather(-1, index), dx.gather(-1, index)) * (8 / math.pi)
        lower = angle.floor()
        fraction = angle - lower
        index = lower.long().remainder_(16)
        hist = x.new_zeros((*x.shape[:3], 16))
        hist.scatter_(-1, index, magnitude * (1 - fraction))
        hist.scatter_(-1, (index + 1) % 16, magnitude * fraction)
        return torch.cat((hist[..., :8] + hist[..., 8:], 0.5 * hist, x), -1)

    def _hog(self, pixels, coarse):
        cells = self._reduce(pixels)
        if coarse:
            cells = self._reduce(cells)
        u = self._windows(cells, 4, 1).unflatten(-1, (27, 16))
        bins = u[..., :24, :].flatten(-2)
        energy = bins.square().mean(-1, keepdim=True) + 0.00012
        bins = (bins * energy.rsqrt()).clamp_max_(4).sqrt_()
        color = u[..., 24:, :].flatten(-2)
        return torch.cat((bins, 2.8 * (color - 0.5), 0.35 * energy.log()), -1)

    @staticmethod
    def _project(x, model):
        return (x - model["center"]) @ model["projection"]

    def _middle(self, raw):
        model = self.local_dictionary
        z = self._unit(self._project(raw, model))
        response = z @ model["atoms"]
        cutoff = response.amax(-1, keepdim=True) * 0.64
        response = (response - cutoff).clamp_min_(0)
        cells = response.unfold(1, 3, 2).unfold(2, 3, 2).mean((-1, -2))
        return self._windows(cells.sqrt_(), 2, 1)

    def _descriptor(self, x, kind):
        if kind == "coarse_rgb":
            return self._raw(self._reduce(x), 1)
        if kind in ("hog", "coarse_hog"):
            return self._hog(self._hog_pixels(x), kind == "coarse_hog")
        raw = self._raw(x, 2)
        return self._middle(raw) if kind == "middle" else raw

    def _samples(self, x, kind, rng):
        ids = rng.permutation(len(x))[:4800]
        samples = []
        for start in range(0, len(ids), 40):
            images = self._images(x[ids[start:start + 40]])
            images[::2] = images[::2].flip((2,))
            local = self._descriptor(images, kind).flatten(1, 2)
            positions = torch.randint(local.shape[1], (len(local), 28), device=self.device,
                                      generator=self.generator)
            samples.append(local.gather(1, positions[..., None].expand(-1, -1, local.size(-1)))
                           .flatten(0, 1))
        return torch.cat(samples)

    @staticmethod
    def _gaussian(model, prior, means, variance):
        inverse = variance.reciprocal()
        model["linear"] = (means * inverse).T.contiguous()
        model["quadratic"] = (-0.5 * inverse).T.contiguous()
        model["offset"] = prior.log() - 0.5 * (means.square() * inverse + variance.log()).sum(1)
        model["mu"] = means
        model["scale"] = inverse.sqrt()
        model["balance"] = prior.rsqrt()[:, None]

    @staticmethod
    def _posterior(z, model):
        logits = z @ model["linear"] + z.square() @ model["quadratic"]
        return (logits + model["offset"]).softmax(-1)

    def _learn(self, samples, dim, count, dictionary):
        center = samples.mean(0)
        centered = samples - center
        values, vectors = torch.linalg.eigh(centered.T @ centered / len(centered))
        values = values[-dim:].clamp_min(0)
        projection = vectors[:, -dim:] * (values + 0.025 * values.mean() + 1e-6).rsqrt()
        model = {"center": center, "projection": projection.contiguous()}
        z = centered @ projection
        del centered
        if dictionary:
            z = self._unit(z)
        count = min(count, len(z))
        indices = torch.randperm(len(z), device=self.device, generator=self.generator)[:count]
        means = z[indices]
        for _ in range(18 if dictionary else 12):
            sums = torch.zeros_like(means)
            mass = z.new_zeros(count)
            penalty = 0 if dictionary else 0.5 * means.square().sum(1)
            for batch in z.split(4096):
                index = (batch @ means.T - penalty).argmax(-1)
                mass.scatter_add_(0, index, torch.ones_like(index, dtype=z.dtype))
                sums.index_add_(0, index, batch)
            means = torch.where(mass[:, None] > 0, sums / mass.clamp_min(1)[:, None], means)
            if dictionary:
                means = self._unit(means)
        if dictionary:
            model["atoms"] = means.T.contiguous()
            return model

        variance = z.var(0, unbiased=False).clamp_min_(0.045).expand_as(means)
        self._gaussian(model, (mass + 1) / (mass.sum() + count), means, variance)
        for _ in range(20):
            mass = z.new_zeros(count)
            first = torch.zeros_like(means)
            second = torch.zeros_like(means)
            for batch in z.split(8192):
                q = self._posterior(batch, model)
                mass += q.sum(0)
                first += q.T @ batch
                second += q.T @ batch.square()
            denom = mass.clamp_min(1e-7)[:, None]
            means = first / denom
            variance = (second / denom - means.square()).clamp_min_(0.045)
            self._gaussian(model, (mass + 1) / (mass.sum() + count), means, variance)
        return model

    def _pool(self, h, w, dictionary):
        y = (torch.arange(h, device=self.device) + 0.5) / h
        x = (torch.arange(w, device=self.device) + 0.5) / w
        pools = [x.new_ones(h, w)]
        for size in ((2, 4) if dictionary else (3,)):
            for row in range(size):
                wy = (1 - (size * y - row - 0.5).abs() / 1.05).clamp_min(0)
                for col in range(size):
                    wx = (1 - (size * x - col - 0.5).abs() / 1.05).clamp_min(0)
                    pools.append(wy[:, None] * wx)
        pool = torch.stack(pools).flatten(1)
        return pool / pool.sum(1, keepdim=True)

    def _views(self, local, model):
        z = self._project(local.flatten(1, 2), model)
        pool = model["pool"]
        if "atoms" in model:
            similarity = self._unit(z) @ model["atoms"]
            top = similarity.topk(min(24, similarity.size(-1)), sorted=False).values
            activation = (similarity - top.amin(-1, keepdim=True)).clamp_min_(0)
            feature = (pool @ activation).clamp_min_(0).sqrt_()
        else:
            q = self._posterior(z, model)
            b, p, k = q.shape
            w = (pool[None, :, None, :] * q.transpose(1, 2)[:, None]).reshape(b, -1, p)
            moments = (w @ torch.cat((z, z.square()), -1)).reshape(b, len(pool), k, -1)
            mass = w.sum(-1).reshape(b, len(pool), k, 1)
            first, second = moments.chunk(2, -1)
            mu, scale = model["mu"], model["scale"]
            residual = first - mass * mu
            variance = (second - mu * (first + residual)) * scale.square() - mass
            fv = torch.cat((residual * scale, variance * (1 / math.sqrt(2))), -1)
            fv = fv * model["balance"]
            feature = (fv.sign() * fv.abs().sqrt()).flatten(2)
        a, b = self._unit(self._unit(feature).flatten(1)).chunk(2)
        return ((a + b) * 0.5).half(), ((a - b) * 0.5).half()

    @staticmethod
    def _kernel(a, b, c, d, gamma):
        even = torch.mm(a, c.T, out_dtype=torch.float32)
        odd = torch.mm(b, d.T, out_dtype=torch.float32)
        return even.sub_(1).mul_(gamma).exp_().mul_(odd.mul_(gamma).cosh_())

    @staticmethod
    def _solve(kernel, targets):
        n = len(kernel)
        block = 1792
        for i in range(0, n, block):
            j = min(n, i + block)
            diag = torch.linalg.cholesky(kernel[i:j, i:j].contiguous())
            kernel[i:j, i:j] = diag
            if j < n:
                panel = torch.linalg.solve_triangular(
                    diag, kernel[j:, i:j].T.contiguous(), upper=False).T.contiguous()
                kernel[j:, i:j] = panel
                for r in range(j, n, block):
                    s = min(r + block, n)
                    kernel[r:, r:s].addmm_(panel[r-j:], panel[r-j:s-j].T, alpha=-1)
        for i in range(0, n, block):
            j = min(i + block, n)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j], targets[i:j], upper=False)
            targets[i:j] = sol
            if j < n:
                targets[j:].addmm_(kernel[j:, i:j], sol, alpha=-1)
        for i in reversed(range(0, n, block)):
            j = min(i + block, n)
            sol = torch.linalg.solve_triangular(kernel[i:j, i:j].T, targets[i:j], upper=True)
            targets[i:j] = sol
            if i:
                targets[:i].addmm_(kernel[i:j, :i].T, sol, alpha=-1)
        return targets

    def _classify_one(self, image):
        x = image.float().mul_(1.0 / 255)
        x = torch.cat((x, x.flip((2,))), 0)
        raw = self._raw(x, 2)
        pixels = self._hog_pixels(x)
        scores = x.new_zeros((1, len(self.classes)))
        for model in self.models:
            kind = model["kind"]
            if kind in ("hog", "coarse_hog"):
                local = self._hog(pixels, kind == "coarse_hog")
            elif kind == "middle":
                local = self._middle(raw)
            elif kind == "coarse_rgb":
                local = self._raw(self._reduce(x), 1)
            else:
                local = raw
            even, odd = self._views(local, model)
            kernel = self._kernel(even, odd, model["even"], model["odd"], model["gamma"])
            scores.addmm_(kernel, self.alpha, alpha=model["weight"])
        return scores.argmax(1)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda")
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.graph = None
        self.models = []
        samples = self._samples(X_train, "rgb", rng)
        self.local_dictionary = self._learn(samples, 48, 128, True)
        del samples
        kernel = torch.zeros((n, n), device=self.device)
        specifications = (
            ("rgb", 24, 48, False, 0.13, 2.7),
            ("coarse_rgb", 24, 48, False, 0.15, 2.7),
            ("hog", 32, 48, False, 0.19, 2.6),
            ("coarse_hog", 32, 48, False, 0.13, 2.4),
            ("dictionary", 64, 768, True, 0.18, 4.2),
            ("middle", 32, 48, False, 0.22, 2.7),
        )
        for kind, dim, count, dictionary, weight, gamma in specifications:
            samples = self._samples(X_train, kind, rng)
            model = self._learn(samples, dim, count, dictionary)
            del samples
            model.update(kind=kind, weight=weight, gamma=gamma)
            for i in range(0, n, 40):
                j = min(i + 40, n)
                images = self._images(X_train[i:j])
                local = self._descriptor(torch.cat((images, images.flip((2,))), 0), kind)
                if i == 0:
                    model["pool"] = self._pool(local.size(1), local.size(2), dictionary)
                even, odd = self._views(local, model)
                if i == 0:
                    model["even"] = even.new_empty((n, even.size(1)))
                    model["odd"] = odd.new_empty((n, odd.size(1)))
                model["even"][i:j] = even
                model["odd"][i:j] = odd
                del images, local, even, odd
            se, so = model["even"], model["odd"]
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                for c in range(0, j, 4096):
                    d = min(c + 4096, j)
                    part = self._kernel(se[i:j], so[i:j], se[c:d], so[c:d], gamma)
                    kernel[i:j, c:d].add_(part, alpha=weight)
            self.models.append(model)
        kernel.diagonal().add_(0.055)
        targets = kernel.new_zeros(n, len(self.classes))
        targets.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.alpha = self._solve(kernel, targets)
        del kernel
        torch.cuda.empty_cache()
        self.static_image = torch.as_tensor(X_train[:1], device=self.device).contiguous().clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._classify_one(self.static_image)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_result = self._classify_one(self.static_image)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return self.classes[:0].copy()
        if len(X) == 1:
            self.static_image.copy_(torch.as_tensor(X))
            self.graph.replay()
            return self.classes[self.static_result.cpu().numpy()]
        source = torch.as_tensor(X, device=self.device)
        indices = torch.empty(len(X), device=self.device, dtype=torch.long)
        for i in range(len(X)):
            self.static_image.copy_(source[i:i + 1])
            self.graph.replay()
            indices[i:i + 1].copy_(self.static_result)
        return self.classes[indices.cpu().numpy()]
