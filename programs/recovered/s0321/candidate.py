import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _images(self, x):
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device).permute(
            0, 3, 1, 2
        ).float().mul_(1.0 / 255)

    def _patches(self, x, kind):
        if kind == 2:
            dx = torch.cat((x[..., 1:], x[..., -1:]), 3)
            dx -= torch.cat((x[..., :1], x[..., :-1]), 3)
            dy = torch.cat((x[:, :, 1:], x[:, :, -1:]), 2)
            dy -= torch.cat((x[:, :, :1], x[:, :, :-1]), 2)
            strongest = (dx.square() + dy.square()).argmax(1, keepdim=True)
            dx = dx.gather(1, strongest)
            dy = dy.gather(1, strongest)
            magnitude = (dx.square() + dy.square()).sqrt()
            orientation = torch.atan2(dy, dx) * (8 / math.pi)
            distance = (orientation - self.angles + 4).remainder(8) - 4
            hist = (1 - distance.abs()).clamp_min_(0) * magnitude
            cells = torch.cat((hist, x), 1).reshape(-1, 11, 16, 2, 16, 2).mean((3, 5))
            blocks = cells.unfold(2, 4, 1).unfold(3, 4, 1)
            blocks = blocks.permute(0, 2, 3, 1, 4, 5)
            grad = blocks[:, :, :, :8].flatten(3)
            grad = grad * (grad.square().mean(-1, keepdim=True) + 0.0003).rsqrt()
            color = blocks[:, :, :, 8:].flatten(3)
            return torch.cat((grad.clamp_max_(4), (color - 0.5) * 3), -1)

        size = (6, 10)[kind]
        blocks = x.unfold(2, size, 2).unfold(3, size, 2)
        blocks = blocks.permute(0, 2, 3, 1, 4, 5)
        if kind == 1:
            blocks = blocks.reshape(*blocks.shape[:4], 5, 2, 5, 2).mean((-1, -3))
        raw = blocks.flatten(3)
        centered = raw - raw.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0015).rsqrt()
        return torch.cat((centered * scale, (blocks.mean((-1, -2)) - 0.5) * 4), -1)

    def _local(self, x, kind):
        if kind < 3:
            return self._patches(x, kind)

        base = 0 if kind == 3 else 2
        center, proj, words = self.models[base][:3]
        raw = self._patches(x, base)
        z = self._unit((raw - center) @ proj)
        # A local spatial histogram describes the arrangement of texture words
        # across a larger patch. Overlapping quadrants retain coarse geometry.
        votes = ((z @ words[:, :128]) - 0.17).clamp_min_(0).square_()
        width = 3 if kind == 3 else 4
        cells = votes.unfold(1, width, 1).unfold(2, width, 1).mean((-1, -2))
        cells = self._unit(cells.clamp_min_(0).sqrt_())
        gap = width - 1
        return torch.cat((cells[:, :-gap, :-gap], cells[:, :-gap, gap:],
                          cells[:, gap:, :-gap], cells[:, gap:, gap:]), -1)

    def _pool(self, side):
        axis = (torch.arange(side, device=self.device) + 0.5) / side
        grids = []
        for cells in (1, 2, 3):
            centers = (torch.arange(cells, device=self.device) + 0.5) / cells
            w = (1 - cells * (axis[None] - centers[:, None]).abs()).clamp_min_(0)
            if cells == 1:
                w.fill_(1)
            grid = (w[:, None, :, None] * w[None, :, None, :]).flatten(2)
            grid = grid.reshape(cells * cells, -1)
            grids.append(grid / grid.sum(1, keepdim=True))
        return torch.cat(grids)

    @staticmethod
    def _gaussian(mu, var, prior):
        inv = var.reciprocal()
        lin = mu * inv
        bias = prior.log() - 0.5 * (mu * lin + var.log()).sum(1)
        return lin.T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _learn(self, X, kind, rng):
        sample = rng.choice(len(X), min(3200, len(X)), replace=False)
        rows = []
        for start in range(0, len(sample), 48):
            ids = sample[start:start + 48]
            p = self._local(self._images(X[ids]), kind)
            side = p.shape[1]
            p = p.flatten(1, 2)
            idx = torch.randint(p.shape[1], (len(ids), 40), device=self.device)
            rows.append(p.gather(1, idx[..., None].expand(-1, -1, p.shape[-1])).flatten(0, 1))
        raw = torch.cat(rows)
        del rows
        center = raw.mean(0)
        raw -= center
        values, vectors = torch.linalg.eigh(raw.T @ raw / len(raw))
        d = min(64 if kind >= 3 else 48, len(values))
        values = values[-d:].clamp_min_(0)
        proj = vectors[:, -d:] * (values + 0.025 * values.mean() + 1e-8).rsqrt()
        z = raw @ proj
        del raw
        unit = self._unit(z)
        k = min(640, len(unit))
        dictionary = unit[torch.randperm(len(unit), device=self.device)[:k]].clone()
        for _ in range(20):
            subset = unit[torch.randint(len(unit), (min(32768, len(unit)),), device=self.device)]
            ids = (subset @ dictionary.T).argmax(1)
            sums = torch.zeros_like(dictionary)
            sums.index_add_(0, ids, subset)
            dictionary = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                                sums, dictionary))

        a = z[:, -min(32, d):].contiguous()
        a2 = a.square()
        g = min(48, len(a))
        mu = a[torch.randperm(len(a), device=self.device)[:g]].clone()
        var = a.var(0, unbiased=False).clamp_min_(0.1).expand_as(mu).clone()
        prior = torch.full((g,), 1.0 / g, device=self.device)
        for _ in range(30):
            lin, quad, bias = self._gaussian(mu, var, prior)
            q = (a @ lin + a2 @ quad + bias).softmax(1)
            count = q.sum(0).clamp_min_(1e-5)
            m = (q.T @ a) / count[:, None]
            v = ((q.T @ a2) / count[:, None] - m.square()).clamp_min_(0.055)
            active = count[:, None] >= 5
            mu = torch.where(active, m, mu)
            var = torch.where(active, v, var)
            prior = count.clamp_min(5)
            prior /= prior.sum()
        return (center, proj, dictionary.T.contiguous(), self._pool(side), mu,
                var.rsqrt(), prior.rsqrt(), self._gaussian(mu, var, prior))

    def _features(self, x, kind):
        center, proj, dictionary, pool, mu, invsd, invprior, params = self.models[kind]
        z = (self._local(x, kind).flatten(1, 2) - center) @ proj
        votes = ((self._unit(z) @ dictionary) - 0.23).clamp_min_(0).square_()
        pooled = (pool @ votes).clamp_min_(0).sqrt_()
        parts = []
        for lo, hi, weight in ((0, 1, 0.4), (1, 5, 0.65), (5, 14, 0.65)):
            parts.append(self._unit(pooled[:, lo:hi].flatten(1)) * weight)

        a = z[:, :, -mu.shape[1]:].contiguous()
        a2 = a.square()
        lin, quad, bias = params
        q = (a @ lin + a2 @ quad + bias).softmax(-1)
        w = (q[:, None] * pool[None, :5, :, None]).transpose(2, 3)
        w = w.reshape(len(x), -1, a.shape[1])
        mass = w.sum(-1).reshape(len(x), 5, len(mu), 1)
        first = (w @ a).reshape(len(x), 5, *mu.shape)
        second = (w @ a2).reshape_as(first)
        residual = first - mass * mu
        second = (second - mu * (first + residual)) * invsd.square() - mass
        fv = torch.cat((residual * invsd, second * math.sqrt(0.5)), -1) * invprior[:, None]
        fv = fv.sign() * fv.abs().sqrt()
        parts.append(self._unit(fv[:, 0].flatten(1)) * 0.85)
        parts.append(self._unit(fv[:, 1:].flatten(1)) * 0.95)
        return torch.cat(parts, 1)

    def _encode(self, x, kind):
        a, b = self._features(torch.cat((x, x.flip((3,))), 0), kind).chunk(2)
        return self._unit(a + b)

    @staticmethod
    def _kernel(sim):
        sim = sim.float().clamp_(-1, 1)
        return 0.35 * sim + 0.30 * sim.square() + 0.15 * sim.pow(3) + 0.20 * (
            3 * (sim - 1)
        ).exp()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.angles = torch.arange(8, device=self.device).reshape(1, 8, 1, 1)
        self.models = []
        self.banks = []
        self.centers = []
        self.mix = (0.18, 0.16, 0.20, 0.25, 0.21)
        gram = torch.zeros((n, n), device=self.device)
        for kind, weight in enumerate(self.mix):
            self.models.append(self._learn(X_train, kind, rng))
            for start in range(0, n, 48):
                feat = self._encode(self._images(X_train[start:start + 48]), kind)
                if start == 0:
                    bank = torch.empty((n, feat.shape[1]), dtype=self.storage, device=self.device)
                    total = torch.zeros(feat.shape[1], device=self.device)
                bank[start:start + len(feat)].copy_(feat)
                total += feat.sum(0)
            center = total / n
            self.centers.append(center)
            for start in range(0, n, 256):
                block = bank[start:start + 256]
                block.copy_(self._unit(block.float() - center))
            self.banks.append(bank)
            for start in range(0, n, 384):
                dots = bank[start:start + 384] @ bank.T
                gram[start:start + len(dots)].add_(self._kernel(dots), alpha=weight)

        gram.diagonal().add_(0.16)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        factor, info = torch.linalg.cholesky_ex(
            gram.T, out=(gram.T, torch.empty((), dtype=torch.int32, device=self.device))
        )
        if info.item():
            raise RuntimeError("Kernel Cholesky factorization failed")
        self.alpha = torch.cholesky_solve(target, factor).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0]
        result = []
        for i in range(len(X)):
            x = self._images(X[i:i + 1])
            scores = None
            for kind, (bank, center, weight) in enumerate(zip(self.banks, self.centers, self.mix)):
                feat = self._unit(self._encode(x, kind) - center).to(self.storage)
                kernel = self._kernel(feat @ bank.T)
                if scores is None:
                    scores = kernel.mul_(weight)
                else:
                    scores.add_(kernel, alpha=weight)
            result.append((scores @ self.alpha).argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()]
