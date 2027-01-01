import numpy as np
import torch


class Classifier:
    def _pixels(self, images):
        x = torch.as_tensor(
            np.ascontiguousarray(images), device=self.device
        ).float().mul_(1.0 / 255.0)
        return x

    def _blocks(self, x, width, stride):
        blocks = x.unfold(1, width, stride).unfold(2, width, stride)
        return blocks.flatten(3)

    def _raw(self, x, width):
        p = self._blocks(x, width, 2)
        p = p.reshape(*p.shape[:3], 3, width * width)
        color = p.mean(-1)
        centered = p - color.unsqueeze(-1)
        contrast = centered.square().mean((-2, -1)).add_(0.0025).sqrt_()
        shape = centered.flatten(3) / contrast.unsqueeze(-1)
        return torch.cat(
            (shape, (color - 0.45) * 8.0, contrast.log().unsqueeze(-1) * 2.0),
            dim=-1,
        )

    def _sample(self, x, transform, count):
        parts = []
        per_image = max(1, (count + len(x) - 1) // len(x))
        for batch in x.split(32):
            desc = transform(batch).flatten(1, 2)
            positions = torch.randint(
                desc.shape[1], (len(batch), per_image),
                generator=self.rng, device=self.device,
            )
            rows = torch.arange(len(batch), device=self.device)[:, None]
            parts.append(desc[rows, positions].reshape(-1, desc.shape[-1]))
        return torch.cat(parts)[:count]

    def _codebook(self, data, dims, components):
        mu = data.mean(0)
        data = data - mu
        cov = data.T @ data / len(data)
        vals, vecs = torch.linalg.eigh(cov)
        vals = vals[-dims:].clamp_min(1e-6)
        proj = vecs[:, -dims:] * (vals + vals.mean() * 0.035).rsqrt()
        z = (data @ proj).contiguous()
        z2 = z.square()
        n, d = z.shape
        k = min(components, n)
        order = torch.randperm(n, generator=self.rng, device=self.device)
        centers = z[order[:k]].clone()
        for _ in range(14):
            dist = centers.square().sum(1) - 2.0 * (z @ centers.T)
            ids = dist.argmin(1)
            sums = torch.zeros_like(centers)
            sums.index_add_(0, ids, z)
            sizes = torch.bincount(ids, minlength=k).float().unsqueeze(1)
            centers = torch.where(sizes > 0, sums / sizes.clamp_min(1), centers)
        var = torch.ones_like(centers)
        prior = torch.full((k,), 1.0 / k, device=self.device)
        for _ in range(10):
            inv = var.reciprocal()
            bias = prior.log() - 0.5 * (centers.square() * inv + var.log()).sum(1)
            q = torch.softmax(
                (z @ (centers * inv).T - 0.5 * (z2 @ inv.T) + bias) / 1.25,
                dim=1,
            )
            mass = q.sum(0).clamp_min(1e-5)
            centers = (q.T @ z) / mass[:, None]
            var = ((q.T @ z2) / mass[:, None] - centers.square()).clamp_min(0.07)
            prior = (mass + 1.0) / (mass.sum() + k)
        inv = var.reciprocal()
        bias = prior.log() - 0.5 * (centers.square() * inv + var.log()).sum(1)
        return (
            mu, proj, (centers * inv).T.contiguous(), inv.T.contiguous(),
            bias, centers, inv.sqrt(), prior,
        )

    def _assign(self, data, model):
        mu, proj, linear, quadratic, bias = model[:5]
        z = (data - mu) @ proj
        q = torch.softmax(
            (z @ linear - 0.5 * (z.square() @ quadratic) + bias) / 1.35,
            dim=-1,
        )
        return z, q

    def _neighborhood(self, z, q):
        x = torch.cat((q.clamp_min(0).sqrt() * 4.0, z * 0.4), dim=-1)
        h = x.shape[1] // 2
        w = x.shape[2] // 2
        x = x[:, :2*h, :2*w].reshape(len(x), h, 2, w, 2, -1).mean((2, 4))
        return self._blocks(x, 3, 1)

    def _layout(self, h, w):
        key = (h, w)
        if key not in self.layouts:
            y = (torch.arange(h, device=self.device) + 0.5) / h
            x = (torch.arange(w, device=self.device) + 0.5) / w
            regions = [torch.ones((h, w), device=self.device)]
            for cy in (0.25, 0.75):
                for cx in (0.25, 0.75):
                    regions.append(
                        (1 - (y[:, None] - cy).abs() * 2).clamp_min(0)
                        * (1 - (x[None, :] - cx).abs() * 2).clamp_min(0)
                    )
            r = torch.stack(regions).flatten(1)
            self.layouts[key] = (r / r.sum(1, keepdim=True)).contiguous()
        return self.layouts[key]

    def _unit(self, x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def _pool(self, z, q, model):
        b, h, w, d = z.shape
        r = self._layout(h, w)
        centers, invsd, prior = model[5:]
        q = q.reshape(b, h*w, -1)
        z = z.reshape(b, h*w, d)
        # Compute the regional sufficient statistics with batched GEMMs.
        weights = (q.transpose(1, 2)[:, None] * r[None, :, None]).flatten(1, 2)
        mass = weights.sum(-1).reshape(b, len(r), -1, 1)
        m1 = (weights @ z).reshape(b, len(r), -1, d)
        m2 = (weights @ z.square()).reshape_as(m1)
        delta = m1 - mass * centers
        variance = m2 - centers * (m1 + delta)
        scale = prior.clamp_min(1e-5).rsqrt()[:, None]
        first = delta * invsd * scale
        second = (variance * invsd.square() - mass) * scale * 0.70710678
        hist = self._unit(mass.squeeze(-1).clamp_min(0).sqrt())
        fv = torch.cat((first, second), dim=-1).flatten(2)
        fv = self._unit(fv.sign() * fv.abs().sqrt())
        return torch.cat((fv, hist * 0.42), dim=-1).flatten(1)

    def _features(self, x):
        groups = []
        for i, width in enumerate(self.widths):
            model = self.models[i]
            z, q = self._assign(self._raw(x, width), model)
            groups.append(self._unit(self._pool(z, q, model)))
            if i == 0:
                local = self._neighborhood(z, q)
                zz, qq = self._assign(local, self.upper)
                groups.append(self._unit(self._pool(zz, qq, self.upper)) * 1.2)
        return (torch.cat(groups, dim=1) / (3.44 ** 0.5)).half()

    def _kernel(self, a, b):
        s = (a @ b.T).float().clamp_(-1, 1)
        return (s - 1).mul_(3.5).exp_()

    def _cross(self, a, f):
        # Reflection is an involution. Average all four orientation pairs.
        x, y = a
        u, v = f
        k = self._kernel(x, u)
        k.add_(self._kernel(y, v))
        k.add_(self._kernel(x, v))
        k.add_(self._kernel(y, u))
        return k.mul_(0.25)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, encoded = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(encoded)
        ids = np.random.default_rng(seed).permutation(n)[:min(n, 4096)]
        examples = self._pixels(X_train[ids])
        self.widths = (6, 10)
        self.layouts = {}
        self.models = []
        for width, dims, k in ((6, 28, 64), (10, 32, 64)):
            data = self._sample(examples, lambda x: self._raw(x, width), 100000)
            self.models.append(self._codebook(data, dims, k))
            del data

        def upper_input(x):
            z, q = self._assign(self._raw(x, 6), self.models[0])
            return self._neighborhood(z, q)

        data = self._sample(examples, upper_input, 80000)
        self.upper = self._codebook(data, 48, 80)
        del data, examples
        for i in range(0, n, 48):
            x = self._pixels(X_train[i:i+48])
            a = self._features(x)
            if i == 0:
                self.bank = tuple(
                    torch.empty((n, a.shape[1]), device=self.device, dtype=a.dtype)
                    for _ in range(2)
                )
            self.bank[0][i:i+len(x)] = a
            self.bank[1][i:i+len(x)] = self._features(x.flip((2,)))
        gram = torch.empty((n, n), device=self.device)
        block = 1024
        for i in range(0, n, block):
            si = slice(i, min(i+block, n))
            left = tuple(arr[si] for arr in self.bank)
            for j in range(0, i+1, block):
                sj = slice(j, min(j+block, n))
                k = self._cross(left, tuple(arr[sj] for arr in self.bank))
                gram[si, sj] = k
                if i != j:
                    gram[sj, si] = k.T
        gram.diagonal().add_(0.075)
        targets = torch.zeros((n, len(self.classes)), device=self.device)
        labels = torch.as_tensor(encoded, device=self.device, dtype=torch.long)
        targets.scatter_(1, labels[:, None], 1.0)
        self.offset = targets.mean(0)
        targets.sub_(self.offset)
        # The symmetric matrix can be factored directly in column-major storage.
        factor = gram.T
        torch.linalg.cholesky(factor, out=factor)
        self.alpha = torch.cholesky_solve(targets, factor).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = []
        for i in range(0, len(X), 32):
            x = self._pixels(X[i:i+32])
            features = self._features(torch.cat((x, x.flip((2,))), dim=0))
            k = self._cross(features.split(len(x)), self.bank)
            labels.append((k @ self.alpha + self.offset).argmax(1).cpu().numpy())
        if not labels:
            return self.classes[:0].copy()
        return self.classes[np.concatenate(labels)]
