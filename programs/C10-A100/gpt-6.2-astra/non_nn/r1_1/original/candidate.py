import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        x = torch.as_tensor(np.ascontiguousarray(x), device=self.device)
        return x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    def _patches(self, x, route):
        if route == 0:
            width, stride = 6, 2
        elif route == 1:
            x = (x[:, :, ::2, ::2] + x[:, :, 1::2, ::2] +
                 x[:, :, ::2, 1::2] + x[:, :, 1::2, 1::2]) * 0.25
            width, stride = 6, 1
        else:
            dx = torch.cat((x[:, :, :, 1:2] - x[:, :, :, :1],
                            (x[:, :, :, 2:] - x[:, :, :, :-2]) * 0.5,
                            x[:, :, :, -1:] - x[:, :, :, -2:-1]), dim=3)
            dy = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                            (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                            x[:, :, -1:] - x[:, :, -2:-1]), dim=2)
            channel = (dx.square() + dy.square()).argmax(dim=1, keepdim=True)
            dx = dx.gather(1, channel)
            dy = dy.gather(1, channel)
            responses = (dx * self.cosines + dy * self.sines).clamp_min_(0)
            x = torch.cat((responses, x * 0.24), dim=1)
            x = x.reshape(len(x), 11, 16, 2, 16, 2).mean((3, 5))
            width, stride = 4, 1

        windows = x.unfold(2, width, stride).unfold(3, width, stride)
        batch, channels, side = windows.shape[:3]
        p = windows.permute(0, 2, 3, 1, 4, 5).reshape(
            batch, side * side, channels * width * width)
        if route < 2:
            p = p - p.mean(-1, keepdim=True)
            p = p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.004)
        else:
            p = p * torch.rsqrt(p.square().mean(-1, keepdim=True) + 0.0003)
        return p

    @staticmethod
    def _unit(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True).clamp_min_(1e-12))

    def _centers(self, x, k):
        centers = x[torch.randperm(len(x), generator=self.rng,
                                   device=self.device)[:k]].clone()
        for _ in range(18):
            ids = torch.randint(len(x), (32768,), device=self.device, generator=self.rng)
            sample = x[ids]
            assignment = (sample @ centers.T).argmax(1)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, assignment, sample)
            centers = self._unit(sums + 0.001 * centers)
        return centers

    def _gmm(self, x):
        k = 32
        means = x[torch.randperm(len(x), device=self.device, generator=self.rng)[:k]]
        var = x.var(0).expand_as(means).clone().clamp_min_(0.03)
        weights = x.new_full((k,), 1.0 / k)
        for _ in range(32):
            sample = x[torch.randint(len(x), (32768,), device=self.device,
                                     generator=self.rng)]
            inv = var.reciprocal()
            bias = weights.log() - 0.5 * (means.square() * inv + var.log()).sum(1)
            prob = (sample @ (means * inv).T -
                    0.5 * (sample.square() @ inv.T) + bias).softmax(1)
            count = prob.sum(0).clamp_min_(1e-4)
            means = (prob.T @ sample) / count[:, None]
            var = ((prob.T @ sample.square()) / count[:, None] -
                   means.square()).clamp_min_(0.035)
            weights = count / count.sum()
        inv = var.reciprocal()
        bias = weights.log() - 0.5 * (means.square() * inv + var.log()).sum(1)
        return (means, var, weights, (means * inv).T.contiguous(),
                (-0.5 * inv).T.contiguous(), bias)

    def _pool(self, side, levels):
        coords = (torch.arange(side, device=self.device) + 0.5) / side
        rows = []
        for level in levels:
            for i in range(level):
                for j in range(level):
                    a = (1 - (coords * level - i - 0.5).abs()).clamp_min_(0)
                    b = (1 - (coords * level - j - 0.5).abs()).clamp_min_(0)
                    h = torch.outer(a, b).flatten()
                    rows.append(h / h.sum())
        return torch.stack(rows)

    def _learn(self, images, route, order):
        samples = []
        for start in range(0, len(order), 64):
            x = self._images(images[order[start:start + 64]])
            x[::2] = x[::2].flip((-1,))
            p = self._patches(x, route)
            ids = torch.randint(p.shape[1], (len(p), 48), device=self.device,
                                generator=self.rng)
            samples.append(p[torch.arange(len(p), device=self.device)[:, None], ids])
        side = math.isqrt(p.shape[1])
        x = torch.cat(samples).reshape(-1, p.shape[-1])
        mean = x.mean(0)
        x.sub_(mean)
        cov = (x.T @ x) / len(x)
        vals, basis = torch.linalg.eigh(cov)
        vals = vals.flip((0,)).clamp_min_(0)
        basis = basis.flip((1,))[:, :80]
        proj = (basis * (vals[:basis.shape[1]] + 0.06 * vals.mean() +
                         1e-5).rsqrt()).contiguous()
        z = x @ proj
        centers = self._centers(self._unit(z), 768)
        gmm = self._gmm(z[:, :24].contiguous())
        return (mean, proj, centers.T.contiguous(), gmm,
                self._pool(side, (1, 2, 3)), self._pool(side, (2,)))

    def _encode(self, images):
        parts = []
        for route, model in enumerate(self.models):
            mean, proj, dictionary, gmm, pool, quadrants = model
            p = (self._patches(images, route) - mean) @ proj
            activation = (self._unit(p) @ dictionary - 0.19).clamp_min_(0)
            pooled = (pool @ activation).clamp_min_(0).sqrt_()
            pooled = self._unit(pooled)
            for lo, hi, weight in ((0, 1, 0.12), (1, 5, 0.34), (5, 14, 0.54)):
                parts.append(pooled[:, lo:hi].flatten(1) *
                             math.sqrt(0.70 * weight / (3 * (hi - lo))))

            z = p[:, :, :24].contiguous()
            means, var, weights, linear, quadratic, bias = gmm
            sq = z.square()
            q = (z @ linear + sq @ quadratic + bias).softmax(-1)
            q = (q[:, None] * quadrants[None, :, :, None]).transpose(-1, -2)
            mass = q.sum(-1, keepdim=True)
            first = q @ z[:, None]
            second = q @ sq[:, None]
            residual = first - mass * means
            curvature = second - 2 * means * first + mass * (means.square() - var)
            fv = torch.cat((residual * var.rsqrt(),
                            curvature / (math.sqrt(2) * var)), -1)
            fv = fv * weights.rsqrt()[None, None, :, None]
            fv = fv.sign() * fv.abs().sqrt_()
            parts.append(self._unit(fv.flatten(2)).flatten(1) * math.sqrt(0.30 / 12))
        return self._unit(torch.cat(parts, 1)).half()

    @staticmethod
    def _kernel(a, b):
        # Unit vectors permit a Gaussian kernel directly from the dot product.
        cosine = (a @ b.T).float().clamp_(-1, 1)
        return (cosine - 1).mul_(4.5).exp_().add_(
            (cosine - 1).mul_(13).exp_(), alpha=0.35)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self.device = torch.device("cuda")
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        angle = torch.arange(8, device=self.device).view(1, 8, 1, 1) * (math.pi / 4)
        self.cosines, self.sines = angle.cos(), angle.sin()
        order = np.random.default_rng(seed).permutation(n)[:4096]
        self.models = [self._learn(X_train, route, order) for route in range(3)]
        for start in range(0, n, 64):
            x = self._images(X_train[start:start + 64])
            original = self._encode(x)
            if start == 0:
                self.bank = torch.empty((2, n, original.shape[1]), device=self.device,
                                        dtype=torch.float16)
            self.bank[0, start:start + len(x)] = original
            self.bank[1, start:start + len(x)] = self._encode(x.flip((-1,)))

        # Fortran strides allow the solver to use column-major storage directly.
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32).T
        for start in range(0, n, 256):
            end = min(n, start + 256)
            block = self._kernel(self.bank[0, start:end], self.bank[0, :end])
            for i, j in ((0, 1), (1, 0), (1, 1)):
                block.add_(self._kernel(self.bank[i, start:end], self.bank[j, :end]))
            block.mul_(0.25)
            gram[start:end, :end] = block
            gram[:start, start:end] = block[:, :start].T
        gram.diagonal().add_(0.035)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        factor, info = torch.linalg.cholesky_ex(gram)
        if info.item():
            del factor
            gram.diagonal().add_(0.15)
            factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = []
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            views = self._encode(torch.cat((x, x.flip((-1,))), dim=0))
            k = self._kernel(views, self.bank[0])
            k.add_(self._kernel(views, self.bank[1]))
            scores = (k[:len(x)] + k[len(x):]) @ self.alpha
            output.append(scores.argmax(1).cpu().numpy())
        if not output:
            return self.classes[:0].copy()
        return self.classes[np.concatenate(output)]
