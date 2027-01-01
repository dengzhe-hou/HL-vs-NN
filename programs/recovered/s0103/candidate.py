import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32

    def _images(self, images):
        if isinstance(images, torch.Tensor):
            images = images.to(self.device)
        else:
            images = torch.as_tensor(np.ascontiguousarray(images), device=self.device)
        return images.permute(0, 3, 1, 2).float().mul_(1.0 / 255)

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _indices(self, n, count):
        return torch.randperm(n, generator=self.generator, device=self.device)[:count]

    def _local(self, x, mode):
        if mode < 2:
            width = (6, 10)[mode]
            patches = x.unfold(2, width, 2).unfold(3, width, 2)
            patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(
                len(x), -1, 3 * width * width)
            patches = patches - patches.mean(-1, keepdim=True)
            return patches * (patches.square().mean(-1, keepdim=True) + 0.004).rsqrt()

        if mode == 3:
            # Describe a larger neighborhood by four overlapping visual-word histograms.
            base = self.models[0]
            z = (self._local(x, 0) - base["mean"]) @ base["projection"]
            similarities = self._unit(z) @ self.neighborhood_words
            codes = (similarities - 0.12).clamp_min_(0).square_()
            codes = codes.reshape(len(x), 14, 14, -1)
            hist = codes.unfold(1, 3, 1).unfold(2, 3, 1).mean((-1, -2))
            hist = self._unit(hist.clamp_min_(0).sqrt_())
            return torch.cat((hist[:, :-3, :-3], hist[:, :-3, 3:],
                              hist[:, 3:, :-3], hist[:, 3:, 3:]), -1).flatten(1, 2)

        dx = torch.cat((x[..., 1:2] - x[..., :1],
                        (x[..., 2:] - x[..., :-2]) * 0.5,
                        x[..., -1:] - x[..., -2:-1]), 3)
        dy = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        (x[:, :, 2:] - x[:, :, :-2]) * 0.5,
                        x[:, :, -1:] - x[:, :, -2:-1]), 2)
        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        dx = dx.gather(1, channel)
        dy = dy.gather(1, channel)
        mag = (dx.square() + dy.square()).sqrt()
        phase = torch.atan2(dy, dx) * (8 / math.pi)
        distance = (phase - self.angles + 8).remainder(16) - 8
        signed = (1 - distance.abs()).clamp_min_(0) * mag
        maps = torch.cat((signed[:, :8] + signed[:, 8:], 0.5 * signed,
                          0.25 * (x - 0.5)), 1)
        cells = maps.reshape(len(x), 27, 16, 2, 16, 2).mean((3, 5))
        patches = cells.unfold(2, 4, 1).unfold(3, 4, 1)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(len(x), 169, -1)
        return patches * (patches.square().mean(-1, keepdim=True) + 0.00016).rsqrt()

    def _pool(self, side, grids):
        axis = (torch.arange(side, device=self.device) + 0.5) / side
        blocks = []
        for grid in grids:
            centers = (torch.arange(grid, device=self.device) + 0.5) / grid
            w = (1 - grid * (axis[None] - centers[:, None]).abs()).clamp_min_(0)
            w = w / w.sum(1, keepdim=True)
            blocks.append((w[:, None, :, None] * w[None, :, None, :]).reshape(
                grid * grid, side * side))
        return torch.cat(blocks)

    @staticmethod
    def _gaussian(mu, var, pi):
        return ((mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                pi.log() - 0.5 * (mu.square() / var + var.log()).sum(1))

    def _learn(self, sample, mode):
        chunks = []
        for images in sample.split(32):
            patches = self._local(images, mode)
            side = math.isqrt(patches.shape[1])
            patches = patches.flatten(0, 1)
            chunks.append(patches[self._indices(len(patches), 1536)])
        data = torch.cat(chunks)
        del chunks
        mean = data.mean(0)
        data.sub_(mean)
        values, axes = torch.linalg.eigh((data.T @ data) / len(data))
        dim = min((84, 112, 96, 112)[mode], len(values))
        values = values[-dim:].flip((0,)).clamp_min_(0)
        floor = 0.00001 if mode == 3 else 0.001
        projection = axes[:, -dim:].flip((1,)) * (
            values + 0.035 * values.mean() + floor).rsqrt()
        data = data @ projection
        unit = self._unit(data)
        centers = unit[self._indices(len(unit), 896)].clone()
        for _ in range(18):
            selected = unit[self._indices(len(unit), 49152)]
            sums = torch.zeros_like(centers)
            for chunk in selected.split(4096):
                groups = (chunk @ centers.T).argmax(1)
                sums.index_add_(0, groups, chunk)
            centers = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                             sums, centers))
        s = data[self._indices(len(data), 65536), :24].contiguous()
        s2 = s.square()
        mu = s[self._indices(len(s), 40)].clone()
        var = s.var(0, unbiased=False).clamp_min_(0.06).expand_as(mu).clone()
        pi = torch.full((len(mu),), 1 / len(mu), device=self.device)
        for _ in range(25):
            linear, quad, bias = self._gaussian(mu, var, pi)
            q = (s @ linear + s2 @ quad + bias).softmax(1)
            count = q.sum(0).clamp_min_(1e-5)
            mu = (q.T @ s) / count[:, None]
            var = ((q.T @ s2) / count[:, None] - mu.square()).clamp_min_(0.06)
            pi = count / count.sum()
        return dict(mean=mean, projection=projection, words=centers.T.contiguous(),
                    gaussian=self._gaussian(mu, var, pi), mu=mu, invstd=var.rsqrt(),
                    invroot=pi.clamp_min(0.001).rsqrt()[:, None],
                    pool=self._pool(side, (1, 2, 3)), regions=self._pool(side, (2,)))

    def _features(self, x, mode):
        m = self.models[mode]
        z = (self._local(x, mode) - m["mean"]) @ m["projection"]
        cos = self._unit(z) @ m["words"]
        code = (cos - (0.13, 0.12, 0.14, 0.11)[mode]).clamp_min_(0).square_()
        hist = self._unit((m["pool"] @ code).clamp_min_(0).sqrt_()).flatten(1)
        s = z[..., :24].contiguous()
        s2 = s.square()
        linear, quad, bias = m["gaussian"]
        q = (s @ linear + s2 @ quad + bias).softmax(-1)
        weights = (m["regions"][None, :, :, None] * q[:, None]).transpose(-1, -2)
        mass = weights.sum(-1, keepdim=True)
        first = weights @ s[:, None]
        second = weights @ s2[:, None]
        mu = m["mu"]
        inv = m["invstd"]
        f1 = (first - mass * mu) * inv
        f2 = ((second - 2 * mu * first + mass * mu.square()) * inv.square() - mass)
        fv = torch.cat((f1, f2 * math.sqrt(0.5)), -1) * m["invroot"]
        fv = self._unit((fv.sign() * fv.abs().sqrt()).flatten(2)).flatten(1)
        return torch.cat((self._unit(hist) * math.sqrt(0.72),
                          self._unit(fv) * math.sqrt(0.28)), 1)

    def _kernel(self, queries, start, stop):
        marginal = None
        joint = None
        size = stop - start
        for query, bank, scale, weight in zip(queries, self.banks, self.scales,
                                               (0.25, 0.24, 0.23, 0.28)):
            # Interleaved orientations permit one matrix product per descriptor.
            dots = (query @ bank[2 * start:2 * stop].T).float()
            dots = dots.reshape(-1, 2, size, 2)
            aligned = torch.stack(((dots[:, 0, :, 0] + dots[:, 1, :, 1]) * 0.5,
                                   (dots[:, 0, :, 1] + dots[:, 1, :, 0]) * 0.5), -1)
            logk = (aligned - 1) * scale
            contribution = logk.exp().mean(-1) * weight
            if marginal is None:
                marginal = contribution
                joint = logk * weight
            else:
                marginal.add_(contribution)
                joint.add_(logk, alpha=weight)
        return marginal.mul_(0.65).add_(joint.exp_().mean(-1), alpha=0.35)

    def _fit_ridge(self, target):
        n = len(target)
        gram = torch.empty((n, n), device=self.device)
        for i in range(0, n, 512):
            end = min(i + 512, n)
            queries = [bank[2 * i:2 * end] for bank in self.banks]
            for j in range(0, end, 4096):
                stop = min(j + 4096, end)
                gram[i:end, j:stop] = self._kernel(queries, j, stop)
        gram.diagonal().add_(0.038)

        # Block Cholesky keeps the full training kernel in one allocation.
        width = 2048
        for i in range(0, n, width):
            end = min(i + width, n)
            diagonal = gram[i:end, i:end].contiguous()
            factor = torch.linalg.cholesky(diagonal)
            gram[i:end, i:end].copy_(factor)
            if end < n:
                panel = torch.linalg.solve_triangular(
                    factor, gram[end:, i:end].T.contiguous(), upper=False).T.contiguous()
                gram[end:, i:end].copy_(panel)
                for j in range(end, n, width):
                    stop = min(j + width, n)
                    gram[j:stop, end:stop].addmm_(
                        panel[j - end:stop - end], panel[:stop - end].T, alpha=-1)
        lower_solution = torch.linalg.solve_triangular(gram, target, upper=False)
        return torch.linalg.solve_triangular(gram.T, lower_solution, upper=True)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        if isinstance(y_train, torch.Tensor):
            y_train = y_train.cpu().numpy()
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.angles = torch.arange(16, device=self.device).reshape(1, 16, 1, 1)
        sample_ids = np.random.default_rng(seed).permutation(n)[:3072]
        sample = self._images(X_train[sample_ids])
        self.models = []
        self.banks = []
        self.scales = []
        for mode in range(4):
            self.models.append(self._learn(sample, mode))
            if mode == 0:
                self.neighborhood_words = self.models[0]["words"][:, :160].contiguous()
            for i in range(0, n, 32):
                x = self._images(X_train[i:i + 32])
                views = torch.stack((x, x.flip((3,))), 1).flatten(0, 1)
                features = self._features(views, mode)
                if i == 0:
                    bank = torch.empty((2 * n, features.shape[1]), device=self.device,
                                       dtype=self.storage)
                bank[2 * i:2 * (i + len(x))].copy_(features)
            self.banks.append(bank)
            selected = bank[2 * self._indices(n, 1024)].float()
            distance = 1 - (selected * selected.roll(1, 0)).sum(1).mean().item()
            self.scales.append(1.7 / max(0.05, distance))
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device).long()[:, None], 1)
        self.prior = target.mean(0)
        self.alpha = self._fit_ridge(target - self.prior)
        axis = torch.arange(32, device=self.device)
        self.shifts = [(axis.sub(dy).clamp(0, 31), axis.sub(dx).clamp(0, 31))
                       for dy, dx in ((-2, -2), (-2, 2), (2, -2), (2, 2))]
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        outputs = []
        for i in range(0, len(X), 4):
            x = self._images(X[i:i + 4])
            translated = [x]
            for rows, cols in self.shifts:
                translated.append(x.index_select(2, rows).index_select(3, cols))
            crops = torch.stack(translated, 1).flatten(0, 1)
            views = torch.stack((crops, crops.flip((3,))), 1).flatten(0, 1)
            queries = [self._features(views, mode).to(self.storage) for mode in range(4)]
            scores = self._kernel(queries, 0, len(self.alpha)) @ self.alpha
            scores = scores.reshape(len(x), 5, -1)
            combined = scores[:, 0] * 0.5 + scores[:, 1:].mean(1) * 0.5 + self.prior
            outputs.append(combined.argmax(1))
        return self.classes[torch.cat(outputs).cpu().numpy()]
