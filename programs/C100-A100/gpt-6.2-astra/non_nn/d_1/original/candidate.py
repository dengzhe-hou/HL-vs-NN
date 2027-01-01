import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.specs = (
            ("rgb", 6, 1, 2, 3, 24, 64),
            ("rgb", 6, 2, 2, 2, 28, 64),
            ("hog", 4, 3, 1, 2, 28, 64),
        )

    def _images(self, x):
        a = np.ascontiguousarray(x)
        return torch.as_tensor(a, device=self.device).permute(0, 3, 1, 2).float().mul_(1 / 255)

    @staticmethod
    def _pool(x, k):
        return torch.ops.aten.avg_pool2d.default(x, [k, k], [k, k])

    def _descriptors(self, x, spec):
        kind, width, scale, stride = spec[:4]
        if kind == "rgb":
            if scale > 1:
                x = self._pool(x, scale)
            p = x.unfold(2, width, stride).unfold(3, width, stride)
            b, c, h, w = p.shape[:4]
            p = p.permute(0, 2, 3, 1, 4, 5).reshape(b, h * w, c, -1)
            color = p.mean(-1)
            p = p - color.unsqueeze(-1)
            contrast = p.square().mean((-1, -2), keepdim=True)
            p = p * (contrast + 0.0016).rsqrt()
            return torch.cat((p.flatten(2), (color - 0.5) * 5,
                              (contrast.flatten(2) + 0.0016).log()), -1), h, w

        gx = torch.empty_like(x)
        gy = torch.empty_like(x)
        gx[:, :, :, 1:-1] = x[:, :, :, 2:] - x[:, :, :, :-2]
        gx[:, :, :, 0] = x[:, :, :, 1] - x[:, :, :, 0]
        gx[:, :, :, -1] = x[:, :, :, -1] - x[:, :, :, -2]
        gy[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
        gy[:, :, 0] = x[:, :, 1] - x[:, :, 0]
        gy[:, :, -1] = x[:, :, -1] - x[:, :, -2]
        channel = (gx.square() + gy.square()).argmax(1, keepdim=True)
        gx = gx.gather(1, channel)
        gy = gy.gather(1, channel)
        mag = (gx.square() + gy.square()).sqrt()
        phase = (torch.atan2(gy, gx) * (8 / math.pi)).remainder_(8)
        lo = phase.floor().long()
        frac = phase - lo
        hist = x.new_zeros((len(x), 8, 32, 32))
        hist.scatter_add_(1, lo % 8, mag * (1 - frac))
        hist.scatter_add_(1, (lo + 1) % 8, mag * frac)
        # The central 30 pixels give the same cell boundaries after reflection.
        cells = self._pool(torch.cat((hist, x), 1)[:, :, 1:31, 1:31], scale)
        p = cells.unfold(2, width, stride).unfold(3, width, stride)
        b, c, h, w = p.shape[:4]
        p = p.permute(0, 2, 3, 1, 4, 5).reshape(b, h * w, c, -1)
        hog = p[:, :, :8].flatten(2)
        level = hog.mean(-1, keepdim=True)
        hog = (hog / (level + 0.004)).clamp_max_(8).sqrt_()
        colors = p[:, :, 8:]
        color = colors.mean(-1, keepdim=True)
        return torch.cat((hog, ((colors - color) * 4).flatten(2),
                          (color.squeeze(-1) - 0.5) * 4, (level + 0.004).log()), -1), h, w

    @staticmethod
    def _mixture_constants(mu, var, prior):
        inv = var.reciprocal()
        return (mu * inv).T.contiguous(), (-0.5 * inv).T.contiguous(), (
            prior.log() - 0.5 * (mu.square() * inv + var.log()).sum(1)
        )

    @staticmethod
    def _posterior(x, x2, constants):
        linear, quadratic, offset = constants
        return (torch.addmm(offset, x, linear).addmm_(x2, quadratic)).softmax(-1)

    def _learn(self, images, spec, rng):
        sample = rng.choice(len(images), min(3500, len(images)), replace=False)
        pieces = []
        for ix in np.array_split(sample, math.ceil(len(sample) / 64)):
            x = self._images(images[ix])
            x[::2] = x[::2].flip((-1,))
            p, h, w = self._descriptors(x, spec)
            indices = torch.as_tensor(rng.integers(h * w, size=(len(ix), 32)),
                                      device=self.device)
            pieces.append(p.gather(1, indices.unsqueeze(-1).expand(-1, -1, p.shape[-1])).flatten(0, 1))
        raw = torch.cat(pieces)
        mean = raw.mean(0)
        raw -= mean
        eig, vec = torch.linalg.eigh(raw.T @ raw / len(raw))
        dim, k = spec[-2:]
        eig = eig[-dim:].clamp_min(1e-5)
        proj = (vec[:, -dim:] * (eig + eig.mean() * 0.015).rsqrt()).contiguous()
        features = (raw @ proj).clamp_(-7, 7)
        x2 = features.square()
        mu = features[rng.choice(len(features), k, replace=False)].clone()
        for i in range(12):
            batch = features if i >= 6 else features[:min(32768, len(features))]
            assign = (batch @ mu.T - 0.5 * mu.square().sum(1)).argmax(1)
            counts = torch.bincount(assign, minlength=k)
            sums = torch.zeros_like(mu).index_add_(0, assign, batch)
            mu = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1)[:, None], mu)
        var = torch.ones_like(mu)
        prior = torch.full((k,), 1 / k, device=self.device)
        for _ in range(22):
            q = self._posterior(features, x2, self._mixture_constants(mu, var, prior))
            mass = q.sum(0).clamp_min_(0.01)
            mu = (q.T @ features) / mass[:, None]
            var = ((q.T @ x2) / mass[:, None] - mu.square()).clamp_min_(0.045)
            prior = mass / mass.sum()
        grid = spec[4]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=self.device),
                                torch.linspace(-1, 1, w, device=self.device), indexing="ij")
        windows = [torch.ones_like(xx)]
        centers = torch.linspace(-1, 1, grid, device=self.device)
        for cy in centers:
            for cx in centers:
                windows.append((1 - (yy - cy).abs() * ((grid - 1) / 2)).clamp_min(0) *
                               (1 - (xx - cx).abs() * ((grid - 1) / 2)).clamp_min(0))
        windows = torch.stack(windows).flatten(1)
        return (mean, proj, self._mixture_constants(mu, var, prior), mu,
                var.rsqrt(), prior.rsqrt(), windows)

    def _encode(self, x, spec, model):
        mean, proj, constants, mu, invstd, weight, windows = model
        p, h, w = self._descriptors(x, spec)
        f = ((p.flatten(0, 1) - mean) @ proj).clamp_(-7, 7)
        f2 = f.square()
        q = self._posterior(f, f2, constants).reshape(len(x), h * w, -1)
        q = (q.transpose(1, 2)[:, None] * windows[None, :, None]).flatten(1, 2)
        mass = q.sum(-1, keepdim=True)
        moments = torch.bmm(q, torch.cat((f, f2), 1).reshape(len(x), h * w, -1))
        shape = (len(x), len(windows), len(mu), -1)
        mass = mass.reshape(shape)
        first, second = moments.reshape(shape).chunk(2, -1)
        delta = first - mass * mu
        first = delta * invstd
        second = ((second - mu * (first / invstd + moments.reshape(shape)[..., :mu.shape[1]]))
                  * invstd.square() - mass) * (1 / math.sqrt(2))
        v = (torch.cat((first, second), -1) * weight[:, None]).flatten(2)
        v = v.sign() * v.abs().sqrt()
        v = v / v.norm(dim=2, keepdim=True).clamp_min_(1e-8)
        v[:, 0] *= math.sqrt((len(windows) - 1) * 0.42)
        v = v.flatten(1)
        return (v / v.norm(dim=1, keepdim=True).clamp_min_(1e-8)).half()

    def _views(self, x, spec, model):
        return self._encode(torch.stack((x, x.flip((-1,))), 1).flatten(0, 1), spec, model)

    def _kernel(self, views):
        total = None
        for v, bank in zip(views, self.banks):
            score = torch.mm(v, bank.T, out_dtype=torch.float32)
            if total is None:
                total = score
            else:
                total.add_(score)
        total.mul_(1 / len(self.banks))
        square = total.square()
        total.mul_(0.22).add_(square, alpha=0.36)
        total.add_(square.square_(), alpha=0.42)
        return total.reshape(len(total) // 2, 2, -1, 2).mean((1, 3))

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda")
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = []
        self.banks = []
        for spec in self.specs:
            model = self._learn(X_train, spec, rng)
            self.models.append(model)
            for start in range(0, n, 48):
                x = self._images(X_train[start:start + 48])
                v = self._views(x, spec, model)
                if start == 0:
                    bank = torch.empty((2 * n, v.shape[-1]), dtype=v.dtype, device=self.device)
                bank[2 * start:2 * start + len(v)].copy_(v)
            self.banks.append(bank)
        gram = torch.empty((n, n), device=self.device)
        for start in range(0, n, 128):
            end = min(start + 128, n)
            gram[start:end] = self._kernel([bank[2 * start:2 * end] for bank in self.banks])
        gram.diagonal().add_(0.12)
        y = torch.zeros((n, len(self.classes)), device=self.device)
        y.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        self.bias = y.mean(0)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(y - self.bias, factor).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=self.classes.dtype)
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            views = [self._views(x, spec, model) for spec, model in zip(self.specs, self.models)]
            scores = self._kernel(views) @ self.alpha + self.bias
            result[start:start + len(x)] = self.classes[scores.argmax(1).cpu().numpy()]
        return result
