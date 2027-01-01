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
        orientation = torch.atan2(dy, dx) * (8.0 / math.pi)
        distance = (orientation - self.angles + 4).remainder(8) - 4
        bins = (1 - distance.abs()).clamp_min_(0) * magnitude
        return torch.cat((bins, x), 1).reshape(-1, 11, 16, 2, 16, 2).mean((3, 5))

    def _raw_patch(self, x, kind):
        size = (6, 10)[kind]
        block = x.unfold(2, size, 2).unfold(3, size, 2).permute(0, 2, 3, 1, 4, 5)
        if kind == 1:
            block = block.reshape(*block.shape[:4], 5, 2, 5, 2).mean((-1, -3))
        raw = block.flatten(3)
        centered = raw - raw.mean(-1, keepdim=True)
        scale = (centered.square().mean(-1, keepdim=True) + 0.0015).rsqrt()
        return torch.cat((centered * scale, (block.mean((-1, -2)) - 0.5) * 4), -1)

    def _local(self, x, kind, cache):
        if kind < 2:
            return self._raw_patch(x, kind)

        if kind == 4:
            if "fine" in cache:
                fine = cache["fine"]
            else:
                fine = self._project(x, 0, self.models[0], cache)
            # Local histograms of fine-scale visual words retain their layout
            # inside a larger patch before the next Fisher encoding.
            words = self._unit(fine) @ self.context_words
            words = (words * 13).softmax(-1).reshape(len(x), 14, 14, -1)
            cells = words.unfold(1, 3, 1).unfold(2, 3, 1).mean((-1, -2))
            cells = cells.clamp_min(0).sqrt()
            blocks = cells.unfold(1, 3, 1).unfold(2, 3, 1)
            # Taking every second cell inside the block gives a wider field.
            wide = cells.unfold(1, 5, 1).unfold(2, 5, 1)
            return wide[..., ::2, ::2].flatten(3)

        if "grad" not in cache:
            cache["grad"] = self._gradient_cells(x)
        cell = cache["grad"]
        size = 4 if kind == 2 else 8
        block = cell.unfold(2, size, 1).unfold(3, size, 1).permute(0, 2, 3, 1, 4, 5)
        if kind == 3:
            block = block.reshape(*block.shape[:4], 4, 2, 4, 2).mean((-1, -3))
        grad = block[:, :, :, :8].flatten(3)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.0003).rsqrt()
        color = block[:, :, :, 8:].flatten(3)
        return torch.cat((grad.clamp_max(4), (color - 0.5) * 3), -1)

    def _pool(self, side):
        axis = (torch.arange(side, device=self.device) + 0.5) / side
        grids = []
        for count in (1, 2, 3):
            centers = (torch.arange(count, device=self.device) + 0.5) / count
            w = (1 - count * (axis[None] - centers[:, None]).abs()).clamp_min(0)
            if count == 1:
                w.fill_(1)
            grid = (w[:, None, :, None] * w[None, :, None, :]).reshape(count * count, -1)
            grids.append(grid / grid.sum(1, keepdim=True))
        return torch.cat(grids)

    @staticmethod
    def _params(mu, var, prior):
        inv = var.reciprocal()
        lin = mu * inv
        bias = prior.log() - 0.5 * (mu * lin + var.log()).sum(1)
        return lin.T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _learn(self, images, kind, rng):
        rows = []
        ids = rng.choice(len(images), min(3000, len(images)), replace=False)
        for start in range(0, len(ids), 48):
            p = self._local(self._images(images[ids[start:start + 48]]), kind, {})
            side = p.shape[1]
            p = p.flatten(1, 2)
            positions = torch.randint(p.shape[1], (len(p), 48), device=self.device)
            rows.append(p.gather(1, positions[:, :, None].expand(-1, -1, p.shape[-1])).flatten(0, 1))
        raw = torch.cat(rows)
        del rows
        center = raw.mean(0)
        raw.sub_(center)
        values, vectors = torch.linalg.eigh(raw.T @ raw / len(raw))
        dims = 64 if kind == 4 else 48
        values = values[-dims:].clamp_min(0)
        proj = (vectors[:, -dims:] * (values + 0.025 * values.mean() + 1e-6).rsqrt()).contiguous()
        z = raw @ proj
        del raw
        unit = self._unit(z)
        k = min(768, len(z))
        dictionary = unit[torch.randperm(len(z), device=self.device)[:k]].clone()
        for _ in range(22):
            subset = unit[torch.randint(len(z), (min(32768, len(z)),), device=self.device)]
            assignment = (subset @ dictionary.T).argmax(1)
            sums = torch.zeros_like(dictionary)
            sums.index_add_(0, assignment, subset)
            dictionary = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                                sums, dictionary))

        d = 32 if kind == 4 else 28
        a = z[:, -d:].contiguous()
        squared = a.square()
        g = min(48, len(a))
        mu = a[torch.randperm(len(a), device=self.device)[:g]].clone()
        var = a.var(0, unbiased=False).clamp_min(0.1).expand_as(mu).clone()
        prior = torch.full((g,), 1.0 / g, device=self.device)
        for _ in range(30):
            lin, quad, bias = self._params(mu, var, prior)
            q = (a @ lin + squared @ quad + bias).softmax(1)
            count = q.sum(0).clamp_min(1e-4)
            new_mu = q.T @ a / count[:, None]
            new_var = (q.T @ squared / count[:, None] - new_mu.square()).clamp_min(0.055)
            active = count[:, None] >= 5
            mu = torch.where(active, new_mu, mu)
            var = torch.where(active, new_var, var)
            prior = count.clamp_min(5)
            prior /= prior.sum()
        return (center, proj, dictionary.T.contiguous(), self._pool(side), mu,
                var.rsqrt(), prior.rsqrt(), self._params(mu, var, prior))

    def _project(self, x, kind, model, cache):
        return (self._local(x, kind, cache).flatten(1, 2) - model[0]) @ model[1]

    def _encode(self, pair, kind, model, cache):
        _, _, dictionary, pool, mu, invsd, invprior, params = model
        z = self._project(pair, kind, model, cache)
        if kind == 0:
            cache["fine"] = z
        cos = self._unit(z) @ dictionary
        pooled = pool @ (cos - 0.23).clamp_min_(0).square_()
        codes = []
        for lo, hi, weight in ((0, 1, 0.4), (1, 5, 0.65), (5, 14, 0.65)):
            codes.append(self._unit(pooled[:, lo:hi].flatten(1).sqrt()) * weight)
        a = z[:, :, -mu.shape[1]:].contiguous()
        squared = a.square()
        lin, quad, bias = params
        q = (a @ lin + squared @ quad + bias).softmax(-1)
        weighted = q[:, None] * pool[None, :5, :, None]
        weighted = weighted.transpose(2, 3).reshape(len(pair), -1, a.shape[1])
        mass = weighted.sum(-1, keepdim=True).reshape(len(pair), 5, len(mu), 1)
        first = (weighted @ a).reshape(len(pair), 5, *mu.shape)
        second = (weighted @ squared).reshape_as(first)
        residual = first - mass * mu
        second = (second - mu * (first + residual)) * invsd.square() - mass
        fv = torch.cat((residual * invsd, second * 0.70710678), -1) * invprior[:, None]
        fv = fv.sign() * fv.abs().sqrt()
        codes.append(self._unit(fv[:, 0].flatten(1)) * 0.85)
        codes.append(self._unit(fv[:, 1:].flatten(1)) * 0.95)
        original, reflected = torch.cat(codes, 1).chunk(2)
        return self._unit(original + reflected).to(self.storage)

    @staticmethod
    def _kernel(sim):
        dot = sim.float().clamp_(-1, 1)
        return (0.45 * dot + 0.55 * dot.pow(3) + (3.5 * (dot - 1)).exp()) * 0.5

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.angles = torch.arange(8, device=self.device).reshape(1, 8, 1, 1)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.models = []
        self.banks = []
        self.mix = (0.19, 0.18, 0.20, 0.20, 0.23)
        n = len(labels)
        gram = torch.zeros((n, n), device=self.device)
        for kind, weight in enumerate(self.mix):
            model = self._learn(X_train, kind, rng)
            self.models.append(model)
            if kind == 0:
                self.context_words = model[2][:, :96].contiguous()
            for start in range(0, n, 40):
                x = self._images(X_train[start:start + 40])
                pair = torch.cat((x, x.flip((3,))), 0)
                feat = self._encode(pair, kind, model, {})
                if start == 0:
                    bank = torch.empty((n, feat.shape[1]), dtype=self.storage, device=self.device)
                bank[start:start + len(feat)] = feat
            self.banks.append(bank)
            for start in range(0, n, 512):
                kernel = self._kernel(bank[start:start + 512] @ bank.T)
                gram[start:start + len(kernel)].add_(kernel, alpha=weight)

        gram.diagonal().add_(0.20)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        info = torch.empty((), dtype=torch.int32, device=self.device)
        factor, info = torch.linalg.cholesky_ex(gram.T, out=(gram.T, info))
        if info.item():
            raise RuntimeError("Kernel Cholesky factorization failed")
        self.alpha = torch.cholesky_solve(target, factor).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = []
        for i in range(len(X)):
            x = self._images(X[i:i + 1])
            pair = torch.cat((x, x.flip((3,))), 0)
            cache = {}
            kernel = None
            for kind, (model, bank, weight) in enumerate(zip(self.models, self.banks, self.mix)):
                feat = self._encode(pair, kind, model, cache)
                contribution = self._kernel(feat @ bank.T)
                if kernel is None:
                    kernel = contribution.mul_(weight)
                else:
                    kernel.add_(contribution, alpha=weight)
            result.append((kernel @ self.alpha).argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()] if result else self.classes[:0]
