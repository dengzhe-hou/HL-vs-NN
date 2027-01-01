import math
import numpy as np
import torch


class Classifier:
    def _images(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(np.ascontiguousarray(x))
        return torch.as_tensor(x, device=self.device).permute(0, 3, 1, 2).float().mul_(1 / 255)

    def _local(self, im, mode):
        b = im.shape[0]
        if mode == 2:
            dx = torch.cat((im[:, :, :, 1:2] - im[:, :, :, :1],
                            (im[:, :, :, 2:] - im[:, :, :, :-2]) * .5,
                            im[:, :, :, -1:] - im[:, :, :, -2:-1]), 3)
            dy = torch.cat((im[:, :, 1:2] - im[:, :, :1],
                            (im[:, :, 2:] - im[:, :, :-2]) * .5,
                            im[:, :, -1:] - im[:, :, -2:-1]), 2)
            power = dx.square() + dy.square()
            channel = power.argmax(1, keepdim=True)
            dx = dx.gather(1, channel)
            dy = dy.gather(1, channel)
            projection = dx * self.cosines + dy * self.sines
            hist = projection.abs().div_(torch.sqrt(dx.square() + dy.square() + 1e-8))
            hist = hist.sub_(.79).clamp_min_(0).mul_(projection.abs())
            cell = torch.cat((hist, im), 1).unfold(2, 4, 2).unfold(3, 4, 2).mean((-1, -2))
            block = cell.unfold(2, 4, 1).unfold(3, 4, 1)
            h = block.shape[2]
            grad = block[:, :8].permute(0, 2, 3, 1, 4, 5).reshape(b, h*h, -1)
            grad = grad / torch.sqrt(grad.square().mean(-1, keepdim=True) + .000015)
            grad = grad.clamp_max_(3.5).sqrt_()
            rgb = block[:, 8:].permute(0, 2, 3, 1, 4, 5).reshape(b, h*h, 3, 16)
            avg = rgb.mean(-1, keepdim=True)
            return torch.cat((grad, ((rgb - avg) * 4).flatten(2), avg.squeeze(-1) * 3), -1)
        size = (6, 12)[mode]
        block = im.unfold(2, size, 2).unfold(3, size, 2)
        h = block.shape[2]
        block = block.permute(0, 2, 3, 1, 4, 5)
        if mode == 1:
            block = block.reshape(b, h, h, 3, 6, 2, 6, 2).mean((5, 7))
        block = block.reshape(b, h*h, 3, 36)
        avg = block.mean(-1, keepdim=True)
        delta = block - avg
        scale = (delta.square().mean((-1, -2), keepdim=True) + .0016).sqrt()
        return torch.cat(((delta / scale).flatten(2), avg.squeeze(-1) * 5,
                          scale.reshape(b, h*h, 1).log()), -1)

    def _posterior(self, x, model):
        linear, quad, offset = model
        return (x @ linear + x.square() @ quad + offset).softmax(-1)

    def _params(self, mu, var, pi):
        return ((mu / var).T.contiguous(), (-.5 / var).T.contiguous(),
                pi.log() - .5 * (mu.square() / var + var.log()).sum(1))

    def _learn(self, X, mode):
        idx = self.rng.choice(len(X), min(len(X), 4800), replace=False)
        parts = []
        for s in range(0, len(idx), 64):
            local = self._local(self._images(X[idx[s:s+64]]), mode)
            positions = torch.randint(local.shape[1], (len(local), 40), device=self.device)
            parts.append(local[torch.arange(len(local), device=self.device)[:, None], positions])
        raw = torch.cat(parts).flatten(0, 1)
        center = raw.mean(0)
        raw = raw - center
        cov = raw.T @ raw / len(raw)
        val, vec = torch.linalg.eigh(cov)
        d = min((32, 40, 48)[mode], len(val))
        basis = (vec[:, -d:] / (val[-d:].clamp_min(0) + .015 * val.mean() + 1e-6).sqrt()).contiguous()
        x = raw @ basis
        k = min(96, len(x))
        mu = x[torch.randperm(len(x), device=self.device)[:k]].clone()
        var = torch.ones_like(mu)
        pi = torch.full((k,), 1/k, device=self.device)
        for step in range(24):
            ids = torch.randint(len(x), (min(49152, len(x)),), device=self.device)
            v = x[ids]
            if step < 7:
                nearest = (v @ mu.T - .5 * mu.square().sum(1)).argmax(1)
                q = torch.zeros((len(v), k), device=self.device)
                q.scatter_(1, nearest[:, None], 1.)
            else:
                q = self._posterior(v, self._params(mu, var, pi))
            count = q.sum(0)
            mass = count.clamp_min(1)[:, None]
            mean = q.T @ v / mass
            mu = torch.where(count[:, None] > 3, mean, v[:k])
            var = (q.T @ v.square() / mass - mean.square()).clamp_(.075, 8)
            var = torch.where(count[:, None] > 3, var, torch.ones_like(var))
            pi = count.clamp_min(4)
            pi = pi / pi.sum()
        h = (14, 11, 12)[mode]
        t = torch.linspace(0, 1, h, device=self.device)
        y, z = torch.meshgrid(t, t, indexing="ij")
        regions = [torch.ones_like(y)]
        for cy in (.23, .77):
            for cz in (.23, .77):
                regions.append(torch.exp(-((y-cy).square() + (z-cz).square()) / .105))
        pool = torch.stack(regions).reshape(1, 5, h*h, 1)
        return center, basis, self._params(mu, var, pi), mu, var.rsqrt(), pi.rsqrt(), pool

    def _encode(self, im, mode):
        center, basis, params, mu, inv, prior, pool = self.models[mode]
        x = (self._local(im, mode) - center) @ basis
        q = self._posterior(x, params)
        w = (pool * q[:, None]).transpose(-1, -2)
        n = w.sum(-1, keepdim=True)
        first = w @ x[:, None]
        second = w @ x.square()[:, None] - 2 * first * mu + n * mu.square()
        first = (first - n * mu) * inv
        second = (second * inv.square() - n) * .70710678
        f = torch.cat((first, second), -1) * prior[:, None]
        f = (f.sign() * f.abs().sqrt()).flatten(2)
        f = f / f.norm(dim=2, keepdim=True).clamp_min_(1e-8)
        return (f.flatten(1) * (1 / math.sqrt(5))).half()

    def _kernel(self, f, bank):
        dot = (f @ bank.T).float()
        return dot.mul_(2.8).sub_(2.8).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(int(seed))
        torch.set_float32_matmul_precision("highest")
        self.rng = np.random.default_rng(seed)
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        device = self.device
        a = torch.arange(8, device=device) * (math.pi / 8)
        self.cosines = a.cos().reshape(1, 8, 1, 1)
        self.sines = a.sin().reshape(1, 8, 1, 1)
        order = self.rng.permutation(n)
        m = min(12288, n)
        self.models = []
        self.banks = []
        design = torch.zeros((2, n, m), device=device)
        for mode in range(3):
            self.models.append(self._learn(X_train, mode))
            fs = []
            for s in range(0, m, 32):
                im = self._images(X_train[order[s:min(s+32, m)]])
                fs.append(self._encode(im, mode))
            bank = torch.cat(fs)
            del fs
            self.banks.append(bank)
            for s in range(0, n, 32):
                end = min(s+32, n)
                im = self._images(X_train[order[s:end]])
                orig = bank[s:end] if end <= m else self._encode(im, mode)
                design[0, s:end].add_(self._kernel(orig, bank), alpha=1/3)
                design[1, s:end].add_(self._kernel(self._encode(im.flip((3,)), mode), bank), alpha=1/3)

        target = torch.zeros((n, len(self.classes)), device=device)
        target.scatter_(1, torch.as_tensor(labels[order], device=device)[:, None], 1.)
        target -= target.mean(0)
        reg = .12
        gram = design[0, :m].clone()
        gram = (gram + gram.T) * (.5 * reg)
        gram.diagonal().add_(.015)
        rhs = torch.zeros((m, target.shape[1]), device=device)
        for view in design:
            for s in range(0, n, 2048):
                v = view[s:s+2048]
                gram.addmm_(v.T, v)
                rhs.addmm_(v.T, target[s:s+2048])
        del design, view, v
        factor, info = torch.linalg.cholesky_ex(gram)
        if info.item():
            gram.diagonal().add_(.25)
            factor = torch.linalg.cholesky(gram)
        self.weights = torch.cholesky_solve(rhs, factor)
        self.predict(X_train[:1])
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = []
        for s in range(0, len(X), 24):
            im = self._images(X[s:s+24])
            both = torch.cat((im, im.flip((3,))), 0)
            kernel = self._kernel(self._encode(both, 0), self.banks[0])
            for mode in (1, 2):
                kernel += self._kernel(self._encode(both, mode), self.banks[mode])
            scores = (kernel[:len(im)] + kernel[len(im):]) @ self.weights
            result.append(scores.argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)] if result else self.classes[:0]
