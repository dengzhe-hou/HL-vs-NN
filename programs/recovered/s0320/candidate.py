import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _images(self, images):
        return torch.as_tensor(np.ascontiguousarray(images), device=self.device).permute(
            0, 3, 1, 2
        ).float().mul_(1.0 / 255.0)

    def _gradient_cells(self, x):
        dx = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), 3)
        dx -= torch.cat((x[:, :, :, :1], x[:, :, :, :-1]), 3)
        dy = torch.cat((x[:, :, 1:], x[:, :, -1:]), 2)
        dy -= torch.cat((x[:, :, :1], x[:, :, :-1]), 2)
        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        dx = dx.gather(1, channel)
        dy = dy.gather(1, channel)
        magnitude = (dx.square() + dy.square()).sqrt()
        angle = torch.atan2(dy, dx) * (8.0 / math.pi)
        delta = (angle - self.angles + 4.0).remainder_(8.0).sub_(4.0)
        hist = (1.0 - delta.abs()).clamp_min_(0) * magnitude
        return torch.cat((hist, x), 1).reshape(-1, 11, 16, 2, 16, 2).mean((3, 5))

    def _raw(self, x, kind):
        if kind < 2:
            size = (6, 10)[kind]
            block = x.unfold(2, size, 2).unfold(3, size, 2)
            block = block.permute(0, 2, 3, 1, 4, 5)
            if kind == 1:
                block = block.reshape(*block.shape[:4], 5, 2, 5, 2).mean((-1, -3))
            raw = block.flatten(3)
            centered = raw - raw.mean(-1, keepdim=True)
            scale = (centered.square().mean(-1, keepdim=True) + 0.0015).rsqrt()
            return torch.cat((centered * scale, (block.mean((-1, -2)) - 0.5) * 4), -1)

        if kind in (2, 3):
            cells = self._gradient_cells(x)
            if kind == 3:
                cells = cells.unfold(2, 2, 1).unfold(3, 2, 1).mean((-2, -1))
                block = cells.unfold(2, 7, 1).unfold(3, 7, 1)[..., ::2, ::2]
            else:
                block = cells.unfold(2, 4, 1).unfold(3, 4, 1)
            block = block.permute(0, 2, 3, 1, 4, 5).flatten(4)
            grad = block[:, :, :, :8].flatten(3)
            scale = (grad.square().mean(-1, keepdim=True) + 0.0003).rsqrt()
            color = block[:, :, :, 8:].flatten(3)
            return torch.cat(((grad * scale).clamp_max_(4), (color - 0.5) * 3), -1)

        # Describe a larger region by the distributions of small-patch words
        # in four overlapping subregions.
        model = self.models[0]
        small = self._raw(x, 0)
        z = (small - model["center"]) @ model["projection"]
        response = (self._unit(z) @ self.context_words - 0.18).clamp_min_(0).square_()
        grid = response.permute(0, 3, 1, 2)
        hist = grid.unfold(2, 3, 1).unfold(3, 3, 1).mean((-1, -2)).sqrt_()
        top = torch.cat((hist[:, :, :-3, :-3], hist[:, :, :-3, 3:]), 1)
        bottom = torch.cat((hist[:, :, 3:, :-3], hist[:, :, 3:, 3:]), 1)
        return torch.cat((top, bottom), 1).permute(0, 2, 3, 1).contiguous()

    def _pool(self, side):
        axis = (torch.arange(side, device=self.device) + 0.5) / side
        grids = []
        for cells in (1, 2, 3):
            centers = (torch.arange(cells, device=self.device) + 0.5) / cells
            weights = (1 - cells * (axis[None] - centers[:, None]).abs()).clamp_min_(0)
            if cells == 1:
                weights.fill_(1)
            grid = (weights[:, None, :, None] * weights[None, :, None, :]).flatten(2)
            grid = grid.flatten(0, 1)
            grids.append(grid / grid.sum(1, keepdim=True))
        return torch.cat(grids)

    @staticmethod
    def _gaussian(mu, var, prior):
        inv = var.reciprocal()
        linear = mu * inv
        bias = prior.log() - 0.5 * (mu * linear + var.log()).sum(1)
        return linear.T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _learn(self, images, kind, rng):
        ids = rng.choice(len(images), min(3000, len(images)), replace=False)
        rows = []
        for start in range(0, len(ids), 48):
            p = self._raw(self._images(images[ids[start:start + 48]]), kind)
            side = p.shape[1]
            p = p.flatten(1, 2)
            idx = torch.randint(p.shape[1], (len(p), 40), device=self.device)
            rows.append(p.gather(1, idx[:, :, None].expand(-1, -1, p.shape[-1])).flatten(0, 1))
        raw = torch.cat(rows)
        del rows
        center = raw.mean(0)
        raw -= center
        values, vectors = torch.linalg.eigh(raw.T @ raw / len(raw))
        dim = 64 if kind == 4 else 48
        values = values[-dim:].clamp_min_(0)
        projection = vectors[:, -dim:] * (values + 0.025 * values.mean() + 1e-6).rsqrt()
        z = raw @ projection
        del raw
        unit = self._unit(z)
        k = min(640, len(z))
        dictionary = unit[torch.randperm(len(z), device=self.device)[:k]].clone()
        for _ in range(24):
            batch = unit[torch.randint(len(z), (min(32768, len(z)),), device=self.device)]
            clusters = (batch @ dictionary.T).argmax(1)
            sums = torch.zeros_like(dictionary)
            sums.index_add_(0, clusters, batch)
            dictionary = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                                 sums, dictionary))
        a = z[:, -28:].contiguous()
        squared = a.square()
        g = min(48, len(a))
        mu = a[torch.randperm(len(a), device=self.device)[:g]].clone()
        var = a.var(0, unbiased=False).clamp_min_(0.1).expand_as(mu).clone()
        prior = torch.full((g,), 1 / g, device=self.device)
        for _ in range(28):
            linear, quad, bias = self._gaussian(mu, var, prior)
            q = (a @ linear + squared @ quad + bias).softmax(1)
            count = q.sum(0).clamp_min_(1e-4)
            new_mu = (q.T @ a) / count[:, None]
            new_var = ((q.T @ squared) / count[:, None] - new_mu.square()).clamp_min_(0.055)
            active = count[:, None] >= 5
            mu = torch.where(active, new_mu, mu)
            var = torch.where(active, new_var, var)
            prior = count.clamp_min(5)
            prior /= prior.sum()
        return dict(center=center, projection=projection, words=dictionary.T.contiguous(),
                    pool=self._pool(side), mu=mu, invsd=var.rsqrt(), invprior=prior.rsqrt(),
                    gaussian=self._gaussian(mu, var, prior))

    def _features(self, x, kind, model):
        raw = self._raw(x, kind).flatten(1, 2)
        z = (raw - model["center"]) @ model["projection"]
        threshold = 0.18 if kind == 4 else 0.23
        val = (self._unit(z) @ model["words"] - threshold).clamp_min_(0).square_()
        pool = model["pool"]
        pooled = (pool @ val).clamp_min_(0).sqrt_()
        codes = []
        for lo, hi, weight in ((0, 1, 0.4), (1, 5, 0.65), (5, 14, 0.65)):
            codes.append(self._unit(pooled[:, lo:hi].flatten(1)) * weight)
        mu = model["mu"]
        a = z[:, :, -mu.shape[1]:].contiguous()
        linear, quad, bias = model["gaussian"]
        squared = a.square()
        q = (a @ linear + squared @ quad + bias).softmax(-1)
        weights = q[:, None] * pool[None, :5, :, None]
        weights = weights.transpose(2, 3).reshape(len(x), -1, a.shape[1])
        mass = weights.sum(-1).reshape(len(x), 5, len(mu), 1)
        first = (weights @ a).reshape(len(x), 5, *mu.shape)
        second = (weights @ squared).reshape_as(first)
        residual = first - mass * mu
        invsd = model["invsd"]
        second = (second - mu * (first + residual)) * invsd.square() - mass
        fv = torch.cat((residual * invsd, second * math.sqrt(0.5)), -1)
        fv *= model["invprior"][:, None]
        fv = fv.sign() * fv.abs().sqrt()
        codes.append(self._unit(fv[:, 0].flatten(1)) * 0.85)
        codes.append(self._unit(fv[:, 1:].flatten(1)) * 0.95)
        return torch.cat(codes, 1)

    def _encode(self, x, kind, model):
        f, reflected = self._features(torch.cat((x, x.flip((3,)))), kind, model).chunk(2)
        return self._unit(f + reflected)

    @staticmethod
    def _kernel(sim):
        s = sim.float().clamp_(-1, 1)
        return 0.43 * s + 0.32 * s.square() + 0.25 * (2.5 * (s - 1)).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
        rng = np.random.default_rng(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.angles = torch.arange(8, device=self.device).reshape(1, 8, 1, 1)
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.banks = []
        n = len(labels)
        gram = torch.zeros((n, n), device=self.device)
        self.mix = (0.19, 0.18, 0.19, 0.18, 0.26)
        for kind, weight in enumerate(self.mix):
            model = self._learn(X_train, kind, rng)
            self.models.append(model)
            if kind == 0:
                self.context_words = model["words"][:, :160].contiguous()
            for start in range(0, n, 40):
                x = self._images(X_train[start:start + 40])
                feat = self._encode(x, kind, model)
                if start == 0:
                    bank = torch.empty((n, feat.shape[1]), device=self.device, dtype=self.storage)
                    total = torch.zeros(feat.shape[1], device=self.device)
                bank[start:start + len(x)] = feat
                total += feat.sum(0)
            # Partial centering reduces the common response of spatial histograms.
            model["offset"] = total * (0.75 / n)
            for start in range(0, n, 512):
                chunk = bank[start:start + 512]
                chunk.copy_(self._unit(chunk.float() - model["offset"]))
            self.banks.append(bank)
            for start in range(0, n, 384):
                sim = bank[start:start + 384] @ bank.T
                gram[start:start + len(sim)].add_(self._kernel(sim), alpha=weight)

        gram.diagonal().add_(0.16)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1.0)
        self.prior = target.mean(0)
        target -= self.prior
        column_major = gram.T
        info = torch.empty((), dtype=torch.int32, device=self.device)
        factor, info = torch.linalg.cholesky_ex(column_major, out=(column_major, info))
        if info.item():
            raise RuntimeError("Kernel Cholesky factorization failed")
        self.alpha = torch.cholesky_solve(target, factor).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0]
        predictions = []
        for i in range(len(X)):
            x = self._images(X[i:i + 1])
            kernel = None
            for kind, (model, bank, weight) in enumerate(zip(self.models, self.banks, self.mix)):
                feat = self._encode(x, kind, model).to(self.storage).float()
                feat = self._unit(feat - model["offset"]).to(self.storage)
                part = self._kernel(feat @ bank.T)
                if kernel is None:
                    kernel = part.mul_(weight)
                else:
                    kernel.add_(part, alpha=weight)
            predictions.append((kernel @ self.alpha + self.prior).argmax(1))
        return self.classes[torch.cat(predictions).cpu().numpy()]
