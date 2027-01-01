import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _images(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.from_numpy(np.ascontiguousarray(x))
        return x.to(device=self.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _indices(self, n, count):
        return torch.randperm(n, generator=self.gen, device=self.device)[:count]

    @staticmethod
    def _blocks(x, size, step):
        p = x.unfold(2, size, step).unfold(3, size, step)
        return p.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, x.shape[1] * size * size)

    def _local(self, x, mode):
        if mode < 2:
            p = self._blocks(x, (6, 10)[mode], 2)
            p = p - p.mean(-1, keepdim=True)
            return p * (p.square().mean(-1, keepdim=True) + 0.004).rsqrt()
        dx = torch.cat((x[..., 1:2] - x[..., :1],
                        (x[..., 2:] - x[..., :-2]) * 0.5,
                        x[..., -1:] - x[..., -2:-1]), 3)
        dy = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        gx, gy = dx.gather(1, channel), dy.gather(1, channel)
        mag = (gx.square() + gy.square()).sqrt()
        phase = torch.atan2(gy, gx) * (8.0 / math.pi)
        dist = (phase - self.angles + 8.0).remainder(16.0) - 8.0
        signed = (1.0 - dist.abs()).clamp_min_(0) * mag
        maps = torch.cat((signed[:, :8] + signed[:, 8:], 0.5 * signed,
                          0.25 * (x - 0.5)), 1)
        cells = maps.reshape(len(x), 27, 16, 2, 16, 2).mean((3, 5))
        p = self._blocks(cells, 4, 1)
        return p * (p.square().mean(-1, keepdim=True) + 0.00016).rsqrt()

    def _pool(self, side, grids):
        pos = (torch.arange(side, device=self.device) + 0.5) / side
        rows = []
        for grid in grids:
            center = (torch.arange(grid, device=self.device) + 0.5) / grid
            w = (1 - (pos[None] - center[:, None]).abs() * grid).clamp_min(0)
            w = w / w.sum(1, keepdim=True)
            rows.append((w[:, None, :, None] * w[None, :, None, :]).reshape(-1, side * side))
        return torch.cat(rows)

    @staticmethod
    def _projection(data, dim, smooth):
        mean = data.mean(0)
        centered = data - mean
        cov = centered.T @ centered / len(centered)
        values, basis = torch.linalg.eigh(cov)
        values = values[-dim:].flip((0,)).clamp_min(0)
        basis = basis[:, -dim:].flip((1,))
        projection = basis * (values + smooth * values.mean() + 1e-6).rsqrt()
        return mean, projection.contiguous()

    @staticmethod
    def _gaussian(mu, var, pi):
        return ((mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                pi.log() - 0.5 * (mu.square() / var + var.log()).sum(1))

    def _codes(self, local, mode):
        model = self.models[mode]
        z = (local - model["mean"]) @ model["proj"]
        cos = self._unit(z) @ model["centers"]
        code = (cos - (0.13, 0.12, 0.14, 0.11)[mode]).clamp_min_(0).square_()
        return z, code

    @staticmethod
    def _cells(code):
        return code.reshape(len(code), 7, 2, 7, 2, -1).mean((2, 4)).clamp_min_(0).sqrt_()

    def _higher(self, code):
        cells = self._unit(self._cells(code))
        reduced = (cells - self.cell_mean) @ self.cell_proj
        return self._blocks(reduced.permute(0, 3, 1, 2), 3, 1)

    def _learn(self, images, mode):
        parts = []
        cell_samples = []
        for batch in images.split(24):
            if mode == 3:
                _, code = self._codes(self._local(batch, 0), 0)
                local = self._higher(code)
            else:
                local = self._local(batch, mode)
            side = math.isqrt(local.shape[1])
            flat = local.flatten(0, 1)
            parts.append(flat[self._indices(len(flat), 1152)])
        data = torch.cat(parts)
        del parts
        mean, proj = self._projection(data, (84, 112, 96, 128)[mode], 0.04)
        data = (data - mean) @ proj
        unit = self._unit(data)
        k = min((1024, 1024, 768, 1024)[mode], len(unit))
        centers = unit[self._indices(len(unit), k)]
        for _ in range(18):
            sample = unit[self._indices(len(unit), 49152)]
            sums = torch.zeros_like(centers)
            for chunk in sample.split(4096):
                labels = (chunk @ centers.T).argmax(1)
                sums.index_add_(0, labels, chunk)
            centers = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                             sums, centers))
        s = data[self._indices(len(data), 65536), :24].contiguous()
        ss = s.square()
        kf = min(40, len(s))
        mu = s[self._indices(len(s), kf)]
        var = s.var(0, unbiased=False).clamp_min(0.05).expand_as(mu).clone()
        pi = var.new_full((kf,), 1 / kf)
        for _ in range(25):
            linear, quad, bias = self._gaussian(mu, var, pi)
            q = (s @ linear + ss @ quad + bias).softmax(1)
            count = q.sum(0).clamp_min(1e-5)
            mu = (q.T @ s) / count[:, None]
            var = ((q.T @ ss) / count[:, None] - mu.square()).clamp_min_(0.06)
            pi = count / count.sum()
        model = dict(mean=mean, proj=proj, centers=centers.T.contiguous(),
                     gaussian=self._gaussian(mu, var, pi), mu=mu, invstd=var.rsqrt(),
                     invroot=pi.clamp_min(0.001).rsqrt(),
                     pool=self._pool(side, (1, 2, 3) if mode < 3 else (1, 2)),
                     regions=self._pool(side, (2,)))
        self.models.append(model)
        if mode == 0:
            for batch in images.split(24):
                _, code = self._codes(self._local(batch, 0), 0)
                cells = self._unit(self._cells(code)).reshape(-1, k)
                cell_samples.append(cells[self._indices(len(cells), 512)])
            self.cell_mean, self.cell_proj = self._projection(torch.cat(cell_samples), 64, 0.12)

    def _encode(self, z, code, mode):
        model = self.models[mode]
        hist = (model["pool"] @ code).clamp_min_(0).sqrt_()
        hist = self._unit(self._unit(hist).flatten(1))
        linear, quad, bias = model["gaussian"]
        mu, invstd = model["mu"], model["invstd"]
        s = z[:, :, :mu.shape[1]].contiguous()
        ss = s.square()
        q = (s @ linear + ss @ quad + bias).softmax(-1)
        weighted = model["regions"][None, :, :, None] * q[:, None]
        qt = weighted.transpose(-1, -2)
        m0 = weighted.sum(2).unsqueeze(-1)
        m1 = qt @ s[:, None]
        m2 = qt @ ss[:, None]
        f1 = (m1 - m0 * mu) * invstd
        f2 = (m2 - 2 * mu * m1 + mu.square() * m0) * invstd.square() - m0
        fv = torch.cat((f1, f2 * math.sqrt(0.5)), -1) * model["invroot"][:, None]
        fv = fv.sign() * fv.abs().sqrt()
        fv = self._unit(self._unit(fv.flatten(2)).flatten(1))
        return torch.cat((hist * math.sqrt(0.73), fv * math.sqrt(0.27)), 1)

    def _features(self, x):
        z, code = self._codes(self._local(x, 0), 0)
        higher = self._higher(code)
        features = [self._encode(z, code, 0)]
        for mode in (1, 2, 3):
            local = higher if mode == 3 else self._local(x, mode)
            z, code = self._codes(local, mode)
            features.append(self._encode(z, code, mode))
        return features

    def _views(self, x):
        # The smaller field of view emphasizes object details in the center.
        crop = x[:, :, 2:30, 2:30]
        zoom = torch.ops.aten.upsample_bilinear2d.default(crop, [32, 32], False)
        views = torch.cat((x, x.flip((3,)), zoom, zoom.flip((3,))))
        result = []
        for f in self._features(views):
            a, b, c, d = f.chunk(4)
            result.append(torch.cat((self._unit(0.72 * a + 0.28 * c),
                                     self._unit(0.72 * b + 0.28 * d)), 1).to(self.dtype))
        return result

    def _kernel(self, queries, start, stop):
        same_sum = cross_sum = mixture = None
        for m, query in enumerate(queries):
            bank = self.bank[m][start:stop]
            a, b = query.chunk(2, dim=1)
            swapped = torch.cat((b, a), dim=1)
            dots = (query @ bank.T).float().mul_(0.5)
            cross = (swapped @ bank.T).float().mul_(0.5)
            dots.sub_(1).mul_(self.scales[m])
            cross.sub_(1).mul_(self.scales[m])
            weight = (0.26, 0.24, 0.23, 0.27)[m]
            if same_sum is None:
                same_sum = weight * dots
                cross_sum = weight * cross
                mixture = weight * (dots.exp() + cross.exp())
            else:
                same_sum.add_(dots, alpha=weight)
                cross_sum.add_(cross, alpha=weight)
                mixture.add_(dots.exp() + cross.exp(), alpha=weight)
        return mixture.mul_(0.32).add_(same_sum.exp_(), alpha=0.18).add_(
            cross_sum.exp_(), alpha=0.18)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.angles = torch.arange(16, device=self.device).reshape(1, 16, 1, 1)
        idx = np.random.default_rng(seed).permutation(n)[:2304]
        sample = self._images(X_train[idx])
        self.models = []
        for mode in range(4):
            self._learn(sample, mode)
        del sample
        self.bank = []
        for i in range(0, n, 16):
            views = self._views(self._images(X_train[i:i + 16]))
            if i == 0:
                self.bank = [v.new_empty((n, v.shape[1])) for v in views]
            for bank, view in zip(self.bank, views):
                bank[i:i + len(view)].copy_(view)
        self.scales = []
        idx = self._indices(n, 512)
        for bank in self.bank:
            f = bank[idx].float()
            distance = 1 - 0.5 * (f * f.roll(1, 0)).sum(1).mean().item()
            self.scales.append(1.55 / max(0.05, distance))
        gram = torch.empty((n, n), device=self.device)
        for i in range(0, n, 512):
            end = min(n, i + 512)
            queries = [bank[i:end] for bank in self.bank]
            for j in range(0, end, 4096):
                stop = min(end, j + 4096)
                gram[i:end, j:stop] = self._kernel(queries, j, stop)
        gram.diagonal().add_(0.04)
        target = gram.new_zeros((n, len(self.classes)))
        target.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        self.prior = target.mean(0)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target - self.prior, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        outputs = []
        for i in range(0, len(X), 16):
            views = self._views(self._images(X[i:i + 16]))
            kernel = self._kernel(views, 0, len(self.alpha))
            outputs.append((kernel @ self.alpha + self.prior).argmax(1))
        return self.classes[torch.cat(outputs).cpu().numpy()]
