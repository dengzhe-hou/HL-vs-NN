import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _unit(x):
        return x * x.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _images(self, x):
        return torch.as_tensor(x, device=self.device).permute(0, 3, 1, 2).float() / 255.0

    def _local(self, x, kind):
        if kind == 2:
            # Soft orientation channels use the color channel with highest
            # gradient magnitude at each pixel.
            dx = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), 3)
            dx -= torch.cat((x[:, :, :, :1], x[:, :, :, :-1]), 3)
            dy = torch.cat((x[:, :, 1:], x[:, :, -1:]), 2)
            dy -= torch.cat((x[:, :, :1], x[:, :, :-1]), 2)
            mag2 = dx.square() + dy.square()
            index = mag2.argmax(1, keepdim=True)
            dx = dx.gather(1, index)
            dy = dy.gather(1, index)
            mag = (dx.square() + dy.square()).clamp_min(1e-12).sqrt()
            pos = torch.atan2(dy, dx) * (8.0 / math.pi)
            delta = (pos - self.angles + 4.0).remainder(8.0) - 4.0
            hist = (1.0 - delta.abs()).clamp_min_(0) * mag
            cell = torch.cat((hist, x), 1).reshape(-1, 11, 16, 2, 16, 2).mean((3, 5))
            block = cell.unfold(2, 4, 1).unfold(3, 4, 1)
            block = block.permute(0, 2, 3, 1, 4, 5).flatten(4)
            grad = block[:, :, :, :8].flatten(3)
            grad = grad * (grad.square().mean(-1, keepdim=True) + 0.0003).rsqrt()
            color = block[:, :, :, 8:].flatten(3)
            return torch.cat((grad.clamp_max(4), (color - 0.5) * 3), -1)

        size = (6, 10)[kind]
        block = x.unfold(2, size, 2).unfold(3, size, 2)
        block = block.permute(0, 2, 3, 1, 4, 5)
        if kind == 1:
            block = block.reshape(*block.shape[:4], 5, 2, 5, 2).mean((-1, -3))
        raw = block.flatten(3)
        avg = raw.mean(-1, keepdim=True)
        centered = raw - avg
        scale = (centered.square().mean(-1, keepdim=True) + 0.0015).rsqrt()
        color = block.mean((-1, -2))
        return torch.cat((centered * scale, (color - 0.5) * 4), -1)

    def _pool(self, side):
        axis = (torch.arange(side, device=self.device) + 0.5) / side
        grids = []
        for cells in (1, 2, 3):
            centers = (torch.arange(cells, device=self.device) + 0.5) / cells
            w = (1 - cells * (axis[None] - centers[:, None]).abs()).clamp_min(0)
            if cells == 1:
                w.fill_(1)
            grid = (w[:, None, :, None] * w[None, :, None, :]).reshape(cells * cells, -1)
            grids.append(grid / grid.sum(1, keepdim=True))
        return torch.cat(grids)

    @staticmethod
    def _gaussian_params(mu, var, prior):
        inv = var.reciprocal()
        linear = mu * inv
        bias = prior.log() - 0.5 * (mu * linear + var.log()).sum(1)
        return linear.T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _learn(self, X, kind, rng):
        rows = []
        sample = rng.choice(len(X), min(3000, len(X)), replace=False)
        for ids in np.array_split(sample, max(1, math.ceil(len(sample) / 80))):
            p = self._local(self._images(X[ids]), kind)
            side = p.shape[1]
            p = p.flatten(1, 2)
            idx = torch.randint(p.shape[1], (len(ids), 48), device=self.device)
            rows.append(p.gather(1, idx[:, :, None].expand(-1, -1, p.shape[-1])).flatten(0, 1))
        raw = torch.cat(rows)
        center = raw.mean(0)
        raw -= center
        values, vectors = torch.linalg.eigh(raw.T @ raw / len(raw))
        dims = min(48, len(values))
        values = values[-dims:].clamp_min(0)
        proj = vectors[:, -dims:] * (values + 0.025 * values.mean() + 1e-5).rsqrt()
        z = raw @ proj
        unit = self._unit(z)
        k = min(640, len(z))
        dictionary = unit[torch.randperm(len(z), device=self.device)[:k]].clone()
        for _ in range(18):
            subset = unit[torch.randint(len(z), (min(32768, len(z)),), device=self.device)]
            ids = (subset @ dictionary.T).argmax(1)
            sums = torch.zeros_like(dictionary)
            sums.index_add_(0, ids, subset)
            dictionary = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                                 sums, dictionary))

        d = min(28, dims)
        a = z[:, -d:].contiguous()
        g = min(48, len(a))
        mu = a[torch.randperm(len(a), device=self.device)[:g]].clone()
        var = a.var(0, unbiased=False).clamp_min(0.1).expand_as(mu).clone()
        prior = torch.full((g,), 1.0 / g, device=self.device)
        for _ in range(28):
            lin, quad, bias = self._gaussian_params(mu, var, prior)
            q = (a @ lin + a.square() @ quad + bias).softmax(1)
            count = q.sum(0).clamp_min(1e-4)
            new_mu = (q.T @ a) / count[:, None]
            new_var = ((q.T @ a.square()) / count[:, None] - new_mu.square()).clamp_min(0.055)
            active = count[:, None] >= 5
            mu = torch.where(active, new_mu, mu)
            var = torch.where(active, new_var, var)
            prior = count.clamp_min(5)
            prior /= prior.sum()
        return (center, proj, dictionary.T.contiguous(), self._pool(side), mu,
                var.rsqrt(), prior.rsqrt(), self._gaussian_params(mu, var, prior))

    def _features(self, x, kind, model):
        center, proj, dictionary, pool, mu, invsd, invprior, params = model
        z = (self._local(x, kind).flatten(1, 2) - center) @ proj
        cos = self._unit(z) @ dictionary
        val = (cos - 0.23).clamp_min_(0).square_()
        pooled = pool @ val
        codes = []
        for lo, hi, weight in ((0, 1, 0.4), (1, 5, 0.65), (5, 14, 0.65)):
            v = pooled[:, lo:hi].clamp_min(0).sqrt()
            codes.append(self._unit(v.flatten(1)) * weight)
        a = z[:, :, -mu.shape[1]:].contiguous()
        lin, quad, bias = params
        squared = a.square()
        q = (a @ lin + squared @ quad + bias).softmax(-1)
        # Aggregate sufficient statistics before forming residuals.
        weighted = q[:, None] * pool[None, :5, :, None]
        weighted = weighted.transpose(2, 3).reshape(len(x), -1, a.shape[1])
        mass = weighted.sum(-1, keepdim=True).reshape(len(x), 5, len(mu), 1)
        first = (weighted @ a).reshape(len(x), 5, *mu.shape)
        second = (weighted @ squared).reshape_as(first)
        residual = first - mass * mu
        second = ((second - mu * (first + residual)) * invsd.square() - mass)
        first = residual * invsd
        fv = torch.cat((first, second * 0.70710678), -1) * invprior[:, None]
        fv = fv.sign() * fv.abs().sqrt()
        codes.append(self._unit(fv[:, 0].flatten(1)) * 0.85)
        codes.append(self._unit(fv[:, 1:].flatten(1)) * 0.95)
        return torch.cat(codes, 1)

    def _encode(self, x, kind, model):
        pair = torch.cat((x, x.flip((3,))), 0)
        a, b = self._features(pair, kind, model).chunk(2)
        return self._unit(a + b).to(self.storage)

    @staticmethod
    def _kernel(dot):
        dot = dot.clamp(-1, 1)
        return (0.45 * dot + 0.55 * dot.pow(3) + (3.5 * (dot - 1)).exp()) * 0.5

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.angles = torch.arange(8, device=self.device).reshape(1, 8, 1, 1)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.banks = []
        gram = torch.zeros((n, n), device=self.device)
        for kind in range(3):
            model = self._learn(X_train, kind, rng)
            self.models.append(model)
            for start in range(0, n, 48):
                feat = self._encode(self._images(X_train[start:start + 48]), kind, model)
                if start == 0:
                    bank = torch.empty((n, feat.shape[1]), dtype=self.storage, device=self.device)
                bank[start:start + len(feat)] = feat
            self.banks.append(bank)
            for start in range(0, n, 512):
                sim = (bank[start:start + 512] @ bank.T).float()
                gram[start:start + len(sim)].add_(self._kernel(sim), alpha=1.0 / 3)
        gram.diagonal().add_(0.22)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1.0)
        # Column-major storage lets the solver reuse the kernel allocation.
        factor, info = torch.linalg.cholesky_ex(gram.T, out=(gram.T, torch.empty(
            (), device=self.device, dtype=torch.int32)))
        if info.item():
            raise RuntimeError("Kernel Cholesky factorization failed")
        self.alpha = torch.cholesky_solve(target, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = []
        for i in range(len(X)):
            # Use identical matrix shapes for every image in every call.
            x = self._images(np.ascontiguousarray(X[i])[None])
            kernel = None
            for kind, (model, bank) in enumerate(zip(self.models, self.banks)):
                feat = self._encode(x, kind, model)
                contribution = self._kernel((feat @ bank.T).float())
                if kernel is None:
                    kernel = contribution
                else:
                    kernel.add_(contribution)
            result.append((kernel @ self.alpha).argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()] if result else self.classes[:0]
