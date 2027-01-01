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

    @staticmethod
    def _windows(x, size, stride):
        return x.unfold(2, size, stride).unfold(3, size, stride).permute(
            0, 2, 3, 1, 4, 5
        )

    def _local(self, x, kind):
        if kind < 2:
            size = (6, 10)[kind]
            blocks = self._windows(x, size, 2)
            if kind == 1:
                blocks = blocks.reshape(*blocks.shape[:4], 5, 2, 5, 2).mean((-3, -1))
            raw = blocks.flatten(3)
            centered = raw - raw.mean(-1, keepdim=True)
            normalized = centered * (
                centered.square().mean(-1, keepdim=True) + 0.0015
            ).rsqrt()
            return torch.cat((normalized, (blocks.mean((-2, -1)) - 0.5) * 4), -1)

        if kind == 4:
            # Describe configurations of local visual words in overlapping regions.
            base = self.models[0]
            z = (self._local(x, 0) - base["center"]) @ base["projection"]
            a = z[..., -base["mu"].shape[1]:]
            linear, quadratic, bias = base["params"]
            posterior = (a @ linear + a.square() @ quadratic + bias).softmax(-1)
            affinity = (self._unit(z) @ base["words"][:, :96] - 0.18).clamp_min_(0)
            field = torch.cat((posterior, affinity.square()), -1).permute(0, 3, 1, 2)
            cells = field.unfold(2, 3, 1).unfold(3, 3, 1).mean((-1, -2))
            blocks = cells.unfold(2, 3, 1).unfold(3, 3, 1)[..., ::2, ::2]
            return blocks.permute(0, 2, 3, 1, 4, 5).flatten(3).clamp_min_(0).sqrt_()

        dx = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), 3) - torch.cat(
            (x[:, :, :, :1], x[:, :, :, :-1]), 3
        )
        dy = torch.cat((x[:, :, 1:], x[:, :, -1:]), 2) - torch.cat(
            (x[:, :, :1], x[:, :, :-1]), 2
        )
        mag2 = dx.square() + dy.square()
        channel = mag2.argmax(1, keepdim=True)
        dx = dx.gather(1, channel)
        dy = dy.gather(1, channel)
        mag = mag2.gather(1, channel).clamp_min_(1e-12).sqrt_()
        position = torch.atan2(dy, dx) * (8.0 / math.pi)
        delta = (position - self.angles + 4.0).remainder_(8.0).sub_(4.0)
        hist = (1.0 - delta.abs()).clamp_min_(0) * mag
        field = torch.cat((hist, x), 1)
        if kind == 2:
            cells = field.reshape(-1, 11, 16, 2, 16, 2).mean((3, 5))
        else:
            cells = field.unfold(2, 4, 2).unfold(3, 4, 2).mean((-1, -2))
        spacing = 1 if kind == 2 else 2
        extent = 3 * spacing + 1
        blocks = self._windows(cells, extent, 1)[..., ::spacing, ::spacing]
        grad = blocks[:, :, :, :8].flatten(3)
        grad = grad * (grad.square().mean(-1, keepdim=True) + 0.0003).rsqrt()
        color = blocks[:, :, :, 8:].flatten(3)
        return torch.cat((grad.clamp_max_(4), (color - 0.5) * 3), -1)

    def _pool(self, side):
        axis = (torch.arange(side, device=self.device) + 0.5) / side
        grids = []
        for cells in (1, 2, 3):
            centers = (torch.arange(cells, device=self.device) + 0.5) / cells
            w = (1 - cells * (axis[None] - centers[:, None]).abs()).clamp_min(0)
            if cells == 1:
                w.fill_(1)
            grid = (w[:, None, :, None] * w[None, :, None, :]).flatten(2)
            grid = grid.flatten(0, 1)
            grids.append(grid / grid.sum(1, keepdim=True))
        return torch.cat(grids)

    @staticmethod
    def _params(mu, var, prior):
        inv = var.reciprocal()
        linear = mu * inv
        bias = prior.log() - 0.5 * (mu * linear + var.log()).sum(1)
        return linear.T.contiguous(), (-0.5 * inv.T).contiguous(), bias

    def _learn(self, X, kind, rng):
        rows = []
        sample = rng.choice(len(X), min(len(X), 3500), replace=False)
        for start in range(0, len(sample), 48):
            x = self._images(X[sample[start:start + 48]])
            if (start // 48) % 2:
                x = x.flip((3,))
            patches = self._local(x, kind)
            side = patches.shape[1]
            patches = patches.flatten(1, 2)
            idx = torch.randint(patches.shape[1], (len(x), 40), device=self.device)
            rows.append(patches.gather(
                1, idx[..., None].expand(-1, -1, patches.shape[-1])
            ).flatten(0, 1))
        raw = torch.cat(rows)
        del rows
        center = raw.mean(0)
        raw -= center
        values, vectors = torch.linalg.eigh(raw.T @ raw / len(raw))
        dims = min(64 if kind == 4 else 48, len(values))
        values = values[-dims:].clamp_min(0)
        projection = vectors[:, -dims:] * (values + 0.025 * values.mean() + 1e-6).rsqrt()
        z = raw @ projection
        del raw
        unit = self._unit(z)
        k = min(640, len(unit))
        words = unit[torch.randperm(len(unit), device=self.device)[:k]]
        for _ in range(22):
            subset = unit[torch.randint(len(unit), (min(32768, len(unit)),), device=self.device)]
            ids = (subset @ words.T).argmax(1)
            sums = torch.zeros_like(words)
            sums.index_add_(0, ids, subset)
            words = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0, sums, words))

        a = z[:, -min(32, dims):].contiguous()
        a2 = a.square()
        g = min(48, len(a))
        mu = a[torch.randperm(len(a), device=self.device)[:g]]
        var = a.var(0, unbiased=False).clamp_min_(0.1).expand_as(mu).clone()
        prior = torch.full((g,), 1.0 / g, device=self.device)
        for _ in range(32):
            linear, quadratic, bias = self._params(mu, var, prior)
            q = (a @ linear + a2 @ quadratic + bias).softmax(-1)
            count = q.sum(0).clamp_min_(1e-5)
            mean = (q.T @ a) / count[:, None]
            variance = ((q.T @ a2) / count[:, None] - mean.square()).clamp_min_(0.055)
            active = count[:, None] >= 5
            mu = torch.where(active, mean, mu)
            var = torch.where(active, variance, var)
            prior = count.clamp_min(5)
            prior /= prior.sum()
        return dict(center=center, projection=projection, words=words.T.contiguous(),
                    pool=self._pool(side), mu=mu, invsd=var.rsqrt(),
                    invprior=prior.rsqrt(), params=self._params(mu, var, prior))

    def _features(self, x, kind, model):
        z = (self._local(x, kind).flatten(1, 2) - model["center"]) @ model["projection"]
        pool = model["pool"]
        affinity = (self._unit(z) @ model["words"] - 0.23).clamp_min_(0).square_()
        pooled = (pool @ affinity).clamp_min_(0).sqrt_()
        codes = [self._unit(pooled[:, lo:hi].flatten(1)) * weight
                 for lo, hi, weight in ((0, 1, 0.4), (1, 5, 0.65), (5, 14, 0.75))]
        mu = model["mu"]
        a = z[..., -mu.shape[1]:].contiguous()
        a2 = a.square()
        linear, quadratic, bias = model["params"]
        q = (a @ linear + a2 @ quadratic + bias).softmax(-1)
        weighted = (pool[None, :5, :, None] * q[:, None]).transpose(2, 3)
        weighted = weighted.reshape(len(x), -1, a.shape[1])
        shape = (len(x), 5, mu.shape[0], -1)
        mass = weighted.sum(-1, keepdim=True).reshape(shape)
        first = (weighted @ a).reshape(shape)
        second = (weighted @ a2).reshape(shape)
        residual = first - mass * mu
        second = (second - mu * (first + residual)) * model["invsd"].square() - mass
        fv = torch.cat((residual * model["invsd"], second * math.sqrt(0.5)), -1)
        fv *= model["invprior"][:, None]
        fv = fv.sign() * fv.abs().sqrt()
        codes.extend((self._unit(fv[:, 0].flatten(1)) * 0.8,
                      self._unit(fv[:, 1:].flatten(1)) * 1.0))
        return torch.cat(codes, -1)

    def _encode(self, x, kind, model):
        direct, reflected = self._features(
            torch.cat((x, x.flip((3,))), 0), kind, model
        ).chunk(2)
        even = self._unit(direct + reflected)
        odd = self._unit(direct - reflected)
        return even.to(self.storage), odd.to(self.storage)

    @staticmethod
    def _kernel(even, odd):
        e = even.float().clamp_(-1, 1)
        o = odd.float().clamp_(-1, 1)
        # Averaging a polynomial over both reflection alignments retains
        # orientation-sensitive agreement through the squared odd inner product.
        return (0.22 * e + 0.26 * e.pow(3) + 0.37 * (3.5 * (e - 1)).exp()
                + 0.15 * (0.4 + 0.6 * e) * o.square())

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.angles = torch.arange(8, device=self.device).reshape(1, 8, 1, 1)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.banks = []
        self.mix = (0.17, 0.19, 0.20, 0.21, 0.23)
        gram = torch.zeros((n, n), device=self.device)
        for kind, weight in enumerate(self.mix):
            model = self._learn(X_train, kind, rng)
            self.models.append(model)
            for start in range(0, n, 40):
                x = self._images(X_train[start:start + 40])
                even, odd = self._encode(x, kind, model)
                if start == 0:
                    bank = torch.empty((n, even.shape[1]), device=self.device, dtype=self.storage)
                    odd_bank = torch.empty_like(bank)
                bank[start:start + len(x)] = even
                odd_bank[start:start + len(x)] = odd
            self.banks.append((bank, odd_bank))
            for start in range(0, n, 320):
                sl = slice(start, min(start + 320, n))
                gram[sl].add_(self._kernel(bank[sl] @ bank.T, odd_bank[sl] @ odd_bank.T),
                              alpha=weight)

        gram.diagonal().add_(0.15)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1.0)
        factor, info = torch.linalg.cholesky_ex(
            gram.T, out=(gram.T, torch.empty((), dtype=torch.int32, device=self.device))
        )
        if info.item():
            raise RuntimeError("Kernel Cholesky factorization failed")
        self.alpha = torch.cholesky_solve(target, factor)
        del factor, gram
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = []
        for i in range(len(X)):
            x = self._images(X[i:i + 1])
            kernel = None
            for kind, (model, banks, weight) in enumerate(zip(self.models, self.banks, self.mix)):
                even, odd = self._encode(x, kind, model)
                similarity = self._kernel(even @ banks[0].T, odd @ banks[1].T)
                if kernel is None:
                    kernel = similarity.mul_(weight)
                else:
                    kernel.add_(similarity, alpha=weight)
            result.append((kernel @ self.alpha).argmax(1))
        return self.classes[torch.cat(result).cpu().numpy()] if result else self.classes[:0]
