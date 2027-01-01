import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        return torch.as_tensor(x, device=self.device).to(torch.float32).permute(0, 3, 1, 2) / 255.0

    def _local(self, x, branch):
        if branch < 2:
            size = (6, 10)[branch]
            p = x.unfold(2, size, 2).unfold(3, size, 2)
            if branch == 1:
                p = p.reshape(*p.shape[:4], 5, 2, 5, 2).mean((5, 7))
            p = p.permute(0, 2, 3, 1, 4, 5).flatten(-2)
            color = p.mean(-1, keepdim=True)
            residual = p - color
            scale = (residual.square().mean((-2, -1), keepdim=True) + 0.0016).sqrt()
            return torch.cat(((residual / scale).flatten(-2),
                              (color.squeeze(-1) - 0.5) * 4,
                              scale.flatten(-2).log() + 2.5), -1)

        dx = torch.cat((x[:, :, :, 1:2] - x[:, :, :, :1],
                        (x[:, :, :, 2:] - x[:, :, :, :-2]) * 0.5,
                        x[:, :, :, -1:] - x[:, :, :, -2:-1]), 3)
        dy = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        idx = (dx.square() + dy.square()).argmax(1, keepdim=True)
        dx, dy = dx.gather(1, idx), dy.gather(1, idx)
        orient = (torch.atan2(dy, dx) * (8 / math.pi)).remainder(8)
        distance = (orient - self.bins).abs()
        votes = (1 - torch.minimum(distance, 8 - distance)).clamp_min_(0)
        votes *= (dx.square() + dy.square()).sqrt()
        cells = torch.cat((votes, x), 1).unfold(2, 4, 2).unfold(3, 4, 2).mean((-2, -1))
        p = cells.unfold(2, 3, 1).unfold(3, 3, 1).permute(0, 2, 3, 1, 4, 5)
        h = p[:, :, :, :8].flatten(-3)
        h = (h / (h.mean(-1, keepdim=True) + 0.006)).sqrt()
        rgb = p[:, :, :, 8:].flatten(-3)
        return torch.cat((h, (rgb - 0.5) * 3), -1)

    def _posterior(self, z, model):
        linear, quadratic, bias = model
        return (z @ linear + z.square() @ quadratic + bias).softmax(-1)

    def _params(self, prior, mu, var):
        return ((mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                prior.log() - 0.5 * (mu.square() / var + var.log()).sum(1))

    def _dictionary(self, raw, dims, k):
        mean = raw.mean(0)
        raw -= mean
        cov = raw.T @ raw / len(raw)
        eig, vec = torch.linalg.eigh(cov)
        eig = eig[-dims:].clamp_min(1e-6)
        proj = (vec[:, -dims:] * eig.rsqrt()).contiguous()
        z = (raw @ proj).clamp_(-7, 7)
        mu = z[self.rng.choice(len(z), k, replace=False)].clone()
        for _ in range(12):
            idx = (2 * (z @ mu.T) - mu.square().sum(1)).argmax(1)
            hot = torch.zeros((len(z), k), device=self.device)
            hot.scatter_(1, idx[:, None], 1)
            count = hot.sum(0)
            mu = torch.where(count[:, None] > 0, (hot.T @ z) / count[:, None].clamp_min(1), mu)
        prior = (count + 1) / (len(z) + k)
        zz = z.square()
        var = ((hot.T @ zz) / count[:, None].clamp_min(1) - mu.square()).clamp_(0.09, 12)
        for _ in range(18):
            q = self._posterior(z, self._params(prior, mu, var))
            count = q.sum(0).clamp_min_(1e-4)
            prior = (count + 1) / (len(z) + k)
            mu = (q.T @ z) / count[:, None]
            var = ((q.T @ zz) / count[:, None] - mu.square()).clamp_(0.065, 16)
        return mean, proj, self._params(prior, mu, var), prior, mu, var

    def _pool(self, side):
        coord = (torch.arange(side, device=self.device) + 0.5) / side
        left = (1.5 - 2 * coord).clamp(0, 1)
        a = torch.stack((left, 1 - left))
        pool = (a[:, None, :, None] * a[None, :, None, :]).reshape(4, -1)
        return torch.cat((torch.ones_like(pool[:1]), pool), 0)

    def _encode(self, x, b):
        raw = self._local(x, b)
        mean, proj, params, prior, mu, var = self.models[b]
        z = ((raw.flatten(1, 2) - mean) @ proj).clamp_(-7, 7)
        q = self._posterior(z, params)
        pool = self.pools[b]
        weighted = (q.transpose(1, 2)[:, None] * pool[None, :, None]).flatten(1, 2)
        n = weighted.sum(-1).reshape(len(x), 5, -1, 1)
        first, second = (weighted @ torch.cat((z, z.square()), -1)).reshape(
            len(x), 5, len(prior), -1).chunk(2, -1)
        delta = first - n * mu
        s = delta / (var * prior[:, None]).sqrt()
        t = (second - mu * (first + delta) - n * var) / (var * (2 * prior[:, None]).sqrt())
        f = torch.cat((s, t), -1).flatten(2)
        f = f.sign() * f.abs().sqrt()
        f /= f.norm(dim=-1, keepdim=True).clamp_min_(1e-8)
        return (f.flatten(1) / math.sqrt(5)).to(torch.float16)

    def _kernel(self, f, g):
        sim = (f @ g.T).float()
        return (sim - 1).mul_(2.8).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(seed)
        self.classes, y = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        self.models, self.pools, self.refs = [], [], []
        self.bins = torch.arange(8, device=self.device)[None, :, None, None]
        n = len(y)
        ids = self.rng.permutation(n)[:min(n, 3072)]
        # A common landmark set keeps the kernel system within a single GPU.
        m = min(n, 12288)
        landmarks = self.rng.permutation(n)[:m]
        design = torch.zeros((n, m), device=self.device)
        for b, dims in enumerate((32, 32, 32)):
            parts = []
            for i in range(0, len(ids), 64):
                x = self._images(X_train[ids[i:i + 64]])
                raw = self._local(x, b)
                side = raw.shape[1]
                raw = raw.flatten(1, 2)
                positions = torch.as_tensor(self.rng.integers(side * side, size=(len(x), 40)),
                                            device=self.device)
                parts.append(raw.gather(1, positions[:, :, None].expand(-1, -1, raw.shape[-1])).flatten(0, 1))
            self.models.append(self._dictionary(torch.cat(parts), dims, min(64, len(ids) * 40)))
            del parts
            self.pools.append(self._pool(side))
            refs = []
            for i in range(0, m, 64):
                x = self._images(X_train[landmarks[i:i + 64]])
                refs.append(self._encode(x, b))
            ref = torch.cat(refs)
            del refs
            self.refs.append(ref)
            for i in range(0, n, 64):
                x = self._images(X_train[i:i + 64])
                for view in (x, x.flip((-1,))):
                    design[i:i + len(x)].add_(self._kernel(self._encode(view, b), ref), alpha=1 / 6)
        self.center = design.mean(0)
        design -= self.center
        target = torch.as_tensor(y, device=self.device)
        labels = torch.zeros((n, len(self.classes)), device=self.device)
        labels.scatter_(1, target[:, None], 1)
        base = labels.mean(0)
        labels -= base
        # Accumulate in double precision because nearby landmark columns correlate.
        gram = torch.zeros((m, m), device=self.device, dtype=torch.float64)
        rhs = torch.zeros((m, len(self.classes)), device=self.device, dtype=torch.float64)
        for i in range(0, n, 1024):
            block = design[i:i + 1024].double()
            gram.addmm_(block.T, block)
            rhs.addmm_(block.T, labels[i:i + len(block)].double())
        del design
        gram.diagonal().add_(0.20)
        chol = torch.linalg.cholesky(gram)
        self.coef = torch.cholesky_solve(rhs, chol).float()
        self.bias = base - self.center @ self.coef
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = []
        for i in range(0, len(X), 32):
            x = self._images(X[i:i + 32])
            views = torch.cat((x, x.flip((-1,))), 0)
            scores = self.bias.expand(len(x), -1).clone()
            for b, ref in enumerate(self.refs):
                k = self._kernel(self._encode(views, b), ref)
                a, c = k.chunk(2, 0)
                scores.addmm_(a + c, self.coef, alpha=1 / 6)
            result.append(scores.argmax(1))
        if not result:
            return np.empty(0, dtype=self.classes.dtype)
        return self.classes[torch.cat(result).cpu().numpy()]
