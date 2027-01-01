import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.scales = ((6, 2, False), (10, 2, False),
                       (16, 3, False), (4, 1, True))
        self.models = []
        self.references = []

    def _images(self, x):
        if not isinstance(x, torch.Tensor):
            x = np.asarray(x)
            if any(s < 0 for s in x.strides):
                x = x.copy(order="C")
        return (torch.as_tensor(x, device=self.device)
                .permute(0, 3, 1, 2).float().mul_(1.0 / 255.0))

    def _descriptors(self, x, scale):
        size, stride, gradient = scale
        if gradient:
            dx = x.roll(-1, 3) - x.roll(1, 3)
            dy = x.roll(-1, 2) - x.roll(1, 2)
            dx[:, :, :, 0] = x[:, :, :, 1] - x[:, :, :, 0]
            dx[:, :, :, -1] = x[:, :, :, -1] - x[:, :, :, -2]
            dy[:, :, 0] = x[:, :, 1] - x[:, :, 0]
            dy[:, :, -1] = x[:, :, -1] - x[:, :, -2]
            channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
            dx = dx.gather(1, channel)
            dy = dy.gather(1, channel)
            hist = (dx * self.cosines + dy * self.sines).clamp_min_(0)
            hist = hist.square() / (dx.square() + dy.square() + 1e-6).sqrt()
            x = torch.cat((hist, x * 0.25), 1)
            x = x.reshape(len(x), 11, 16, 2, 16, 2).mean((3, 5))
        p = x.unfold(2, size, stride).unfold(3, size, stride)
        p = p.permute(0, 2, 3, 1, 4, 5).contiguous()
        if not gradient and size >= 10:
            p = p.reshape(*p.shape[:-2], size // 2, 2, size // 2, 2).mean((-3, -1))
        mean = p.mean((-2, -1), keepdim=True)
        p = p - mean
        energy = p.square().mean((-3, -2, -1), keepdim=True)
        p = p / (energy + (0.025 if gradient else 0.045) ** 2).sqrt()
        return torch.cat((p.flatten(3), mean.flatten(3) * 3,
                          (energy + 1e-5).log().flatten(3) * 0.35), -1)

    def _posterior(self, x, model):
        inv, linear, bias = model["posterior"]
        return (x.square() @ inv + x @ linear + bias).softmax(-1)

    def _set_distribution(self, model, means, var, weights):
        var = var.clamp_min(0.045)
        model.update(means=means, var=var, weights=weights)
        model["posterior"] = (
            (-0.5 / var).T.contiguous(),
            (means / var).T.contiguous(),
            weights.log() - 0.5 * (means.square() / var + var.log()).sum(1)
        )

    def _learn(self, data, scale, rng):
        selected = rng.permutation(len(data))[:2048]
        samples = []
        for start in range(0, len(selected), 48):
            indices = selected[start:start + 48]
            desc = self._descriptors(self._images(data[indices]), scale)
            side = desc.shape[1]
            desc = desc.flatten(1, 2)
            pos = rng.integers(desc.shape[1], size=(len(indices), 32))
            samples.append(desc[torch.arange(len(indices), device=self.device)[:, None],
                                torch.as_tensor(pos, device=self.device)])
        raw = torch.cat(samples).flatten(0, 1)
        offset = raw.mean(0)
        raw -= offset
        eig, vec = torch.linalg.eigh(raw.T @ raw / len(raw))
        dims = min(32, raw.shape[1])
        proj = (vec[:, -dims:] / (eig[-dims:].clamp_min(0) + 0.008).sqrt()).contiguous()
        x = raw @ proj
        del raw, samples
        k = min(48, len(x))
        centers = x[rng.choice(len(x), k, replace=False)].clone()
        for _ in range(10):
            assignments = (x @ centers.T - centers.square().sum(1) * 0.5).argmax(1)
            counts = torch.bincount(assignments, minlength=k)
            sums = torch.zeros_like(centers).index_add_(0, assignments, x)
            centers = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1),
                                  x[rng.integers(len(x), size=k)])
        model = dict(offset=offset, proj=proj)
        self._set_distribution(model, centers, torch.ones_like(centers),
                               x.new_full((k,), 1 / k))
        xx = x.square()
        for _ in range(18):
            q = self._posterior(x, model)
            count = q.sum(0).clamp_min_(1e-5)
            mu = q.T @ x / count[:, None]
            var = q.T @ xx / count[:, None] - mu.square()
            self._set_distribution(model, mu, var + 0.012, count / count.sum())
        axis = torch.linspace(-1, 1, side, device=self.device)
        y, z = torch.meshgrid(axis, axis, indexing="ij")
        pool = [torch.ones_like(y)]
        for a in (-0.65, 0.65):
            for b in (-0.65, 0.65):
                pool.append(torch.exp(-((y - a).square() + (z - b).square()) / 0.52))
        pool.append(torch.exp(-(y.square() + z.square()) / 0.42))
        model["pool"] = torch.stack(pool).flatten(1)
        model["dim"] = len(pool) * k * dims * 2
        return model

    def _features(self, images, scale, model):
        n = len(images)
        both = torch.cat((images, images.flip((3,))), 0)
        p = self._descriptors(both, scale).flatten(1, 2)
        x = (p - model["offset"]) @ model["proj"]
        q = self._posterior(x, model)
        pooled = (q[:, None] * model["pool"][None, :, :, None]).transpose(2, 3)
        count = pooled.sum(-1, keepdim=True)
        sums = pooled @ x[:, None]
        mu, var = model["means"], model["var"]
        delta = sums - count * mu
        first = delta * var.rsqrt()
        second = ((pooled @ x.square()[:, None] - sums * mu - delta * mu) / var
                  - count) * (0.5 ** 0.5)
        fv = torch.cat((first, second), -1) * model["weights"].rsqrt()[:, None]
        fv = fv.sign() * fv.abs().sqrt()
        fv = fv.flatten(2)
        fv = fv / fv.norm(dim=-1, keepdim=True).clamp_min_(1e-8)
        fv = (fv[:n] + fv[n:]).flatten(1)
        return (fv / fv.norm(dim=1, keepdim=True).clamp_min_(1e-8)).to(self.storage)

    def _kernel(self, dot):
        dot = dot / len(self.scales)
        return dot * 0.4 + dot.square() * 0.4 + dot.pow(3) * 0.2

    def _solve(self, gram, targets):
        n = len(gram)
        width = 1024
        for i in range(0, n, width):
            j = min(i + width, n)
            diag = gram[i:j, i:j]
            factor = torch.linalg.cholesky(diag.contiguous())
            diag.copy_(factor)
            targets[i:j] = torch.linalg.solve_triangular(factor, targets[i:j], upper=False)
            if j == n:
                break
            panel = torch.linalg.solve_triangular(
                factor, gram[j:, i:j].T.contiguous(), upper=False).T.contiguous()
            gram[j:, i:j].copy_(panel)
            targets[j:].addmm_(panel, targets[i:j], alpha=-1)
            for a in range(j, n, width):
                b = min(a + width, n)
                gram[a:b, j:b].addmm_(panel[a-j:b-j], panel[:b-j].T, alpha=-1)
        for i in reversed(range(0, n, width)):
            j = min(i + width, n)
            if j < n:
                targets[i:j].addmm_(gram[j:, i:j].T, targets[j:], alpha=-1)
            targets[i:j] = torch.linalg.solve_triangular(
                gram[i:j, i:j].T.contiguous(), targets[i:j], upper=True)
        return targets

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.models = []
        self.references = []
        seed = int(seed)
        rng = np.random.default_rng(seed if seed >= 0 else seed % (1 << 64))
        if not isinstance(X_train, torch.Tensor):
            X_train = np.asarray(X_train)
        if isinstance(y_train, torch.Tensor):
            y_train = y_train.cpu().numpy()
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        angles = torch.arange(8, device=self.device) * (math.pi / 4)
        self.cosines = angles.cos().reshape(1, 8, 1, 1)
        self.sines = angles.sin().reshape(1, 8, 1, 1)
        gram = torch.empty((n, n), dtype=torch.float32, device=self.device)
        for index, scale in enumerate(self.scales):
            model = self._learn(X_train, scale, rng)
            self.models.append(model)
            refs = torch.empty((n, model["dim"]), dtype=self.storage, device=self.device)
            for i in range(0, n, 32):
                imgs = self._images(X_train[i:i+32])
                refs[i:i+32] = self._features(imgs, scale, model)
            for i in range(0, n, 256):
                rows = refs[i:i+256] @ refs.T
                if index == 0:
                    gram[i:i+256].copy_(rows)
                else:
                    gram[i:i+256].add_(rows)
            self.references.append(refs.cpu())
            del refs, rows
        for i in range(0, n, 256):
            gram[i:i+256].copy_(self._kernel(gram[i:i+256]))
        gram.diagonal().add_(0.12)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        targets.scatter_(1, torch.as_tensor(labels, dtype=torch.long,
                                            device=self.device).reshape(-1, 1), 1)
        self.priors = targets.mean(0)
        self.alpha = self._solve(gram, targets - self.priors)
        del gram
        self.references = [ref.to(self.device) for ref in self.references]
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not isinstance(X, torch.Tensor):
            X = np.asarray(X)
        if X.ndim == 3:
            X = X[None]
        result = []
        for i in range(0, len(X), 32):
            imgs = self._images(X[i:i+32])
            dot = None
            for scale, model, refs in zip(self.scales, self.models, self.references):
                fv = self._features(imgs, scale, model)
                part = (fv @ refs.T).float()
                if dot is None:
                    dot = part
                else:
                    dot.add_(part)
            scores = self._kernel(dot) @ self.alpha + self.priors
            result.append(self.classes[scores.argmax(1).cpu().numpy()])
        return np.concatenate(result) if result else self.classes[:0].copy()
