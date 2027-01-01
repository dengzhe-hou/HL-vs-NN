import math

import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32
        self.mix = (0.29, 0.25, 0.26, 0.20)

    def _images(self, images):
        if not isinstance(images, torch.Tensor):
            images = torch.from_numpy(np.ascontiguousarray(images))
        return images.to(self.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min_(1e-12).rsqrt_()

    def _gradient_maps(self, x):
        dx = torch.cat((x[..., 1:2] - x[..., :1],
                        0.5 * (x[..., 2:] - x[..., :-2]),
                        x[..., -1:] - x[..., -2:-1]), dim=3)
        dy = torch.cat((x[:, :, 1:2] - x[:, :, :1],
                        0.5 * (x[:, :, 2:] - x[:, :, :-2]),
                        x[:, :, -1:] - x[:, :, -2:-1]), dim=2)
        channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
        gx, gy = dx.gather(1, channel), dy.gather(1, channel)
        mag = (gx.square() + gy.square()).sqrt_()
        phase = torch.atan2(gy, gx) * (8.0 / math.pi)
        distance = (phase - self.angles + 8.0).remainder_(16.0).sub_(8.0).abs_()
        signed = (1.0 - distance).clamp_min_(0) * mag
        unsigned = signed[:, :8] + signed[:, 8:]
        return torch.cat((unsigned, signed * 0.5, (x - 0.5) * 0.25), dim=1)

    def _local(self, x, mode, maps=None):
        if mode < 2:
            width = (6, 10)[mode]
            blocks = x.unfold(2, width, 2).unfold(3, width, 2)
            blocks = blocks.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 3 * width**2)
            blocks = blocks - blocks.mean(-1, keepdim=True)
            return blocks * (blocks.square().mean(-1, keepdim=True) + 0.004).rsqrt()

        if maps is None:
            maps = self._gradient_maps(x)
        if mode == 2:
            cells = maps.reshape(len(x), 27, 16, 2, 16, 2).mean((3, 5))
        else:
            cells = maps.unfold(2, 4, 2).unfold(3, 4, 2).mean((-1, -2))
        spacing = 1 if mode == 2 else 2
        span = 1 + 3 * spacing
        blocks = cells.unfold(2, span, 1).unfold(3, span, 1)
        blocks = blocks[..., ::spacing, ::spacing]
        blocks = blocks.permute(0, 2, 3, 1, 4, 5).reshape(len(x), -1, 432)
        return blocks * (blocks.square().mean(-1, keepdim=True) + 0.00016).rsqrt()

    def _pool(self, side, sizes):
        pos = (torch.arange(side, device=self.device) + 0.5) / side
        weights = []
        for size in sizes:
            centers = (torch.arange(size, device=self.device) + 0.5) / size
            w = (1.0 - size * (pos[None] - centers[:, None]).abs()).clamp_min_(0)
            w = w / w.sum(1, keepdim=True)
            weights.append((w[:, None, :, None] * w[None, :, None, :]).reshape(
                size * size, side * side))
        return torch.cat(weights)

    def _pick(self, n, k):
        return torch.randperm(n, device=self.device, generator=self.gen)[:k]

    @staticmethod
    def _gaussian(mu, var, prior):
        return ((mu / var).T.contiguous(), (-0.5 / var).T.contiguous(),
                prior.log() - 0.5 * (mu.square() / var + var.log()).sum(-1))

    def _learn(self, images, mode):
        pieces = []
        for batch in images.split(32):
            patches = self._local(batch, mode)
            side = math.isqrt(patches.shape[1])
            flat = patches.flatten(0, 1)
            pieces.append(flat[self._pick(len(flat), 1792)])
        data = torch.cat(pieces)
        del pieces
        mean = data.mean(0)
        data.sub_(mean)
        eig, basis = torch.linalg.eigh(data.T @ data / len(data))
        dim = (88, 128, 112, 112)[mode]
        eig = eig[-dim:].flip((0,)).clamp_min_(0)
        basis = basis[:, -dim:].flip((1,)) * (eig + 0.035 * eig.mean() + 0.001).rsqrt()
        data = data @ basis
        directions = self._unit(data)
        centers = directions[self._pick(len(data), 1024)].clone()
        for _ in range(22):
            sums = torch.zeros_like(centers)
            for chunk in directions[self._pick(len(data), 49152)].split(4096):
                ids = (chunk @ centers.T).argmax(1)
                sums.index_add_(0, ids, chunk)
            centers = self._unit(torch.where(sums.square().sum(1, keepdim=True) > 0,
                                             sums, centers))

        s = data[self._pick(len(data), 65536), :32].contiguous()
        ss = s.square()
        mu = s[self._pick(len(s), 48)].clone()
        var = s.var(0, unbiased=False).clamp_min_(0.06).expand_as(mu).clone()
        prior = torch.full((len(mu),), 1.0 / len(mu), device=self.device)
        for _ in range(30):
            lin, quad, bias = self._gaussian(mu, var, prior)
            q = (s @ lin + ss @ quad + bias).softmax(1)
            counts = q.sum(0).clamp_min_(1e-5)
            mu = (q.T @ s) / counts[:, None]
            var = ((q.T @ ss) / counts[:, None] - mu.square()).clamp_min_(0.06)
            prior = counts / counts.sum()
        lin, quad, bias = self._gaussian(mu, var, prior)
        return (basis, mean @ basis, centers.T.contiguous(), lin, quad, bias, mu,
                var.rsqrt(), prior.clamp_min(0.001).rsqrt(),
                self._pool(side, (1, 2, 3)), self._pool(side, (2,)))

    def _features(self, x, mode, maps):
        basis, offset, centers, lin, quad, bias, mu, inv, weight, pool, regions = self.models[mode]
        z = self._local(x, mode, maps) @ basis - offset
        activation = self._unit(z) @ centers
        activation.sub_((0.13, 0.12, 0.14, 0.14)[mode]).clamp_min_(0).square_()
        hist = self._unit((pool @ activation).clamp_min_(0).sqrt_()).flatten(1)

        s = z[..., :mu.shape[1]].contiguous()
        ss = s.square()
        q = (s @ lin + ss @ quad + bias).softmax(-1)
        weighted = regions[None, :, :, None] * q[:, None]
        mass = weighted.sum(2).unsqueeze(-1)
        first = weighted.transpose(-1, -2) @ s[:, None]
        second = weighted.transpose(-1, -2) @ ss[:, None]
        residual = (first - mass * mu) * inv
        curvature = ((second - 2 * mu * first + mass * mu.square()) * inv.square() - mass)
        fisher = torch.cat((residual, curvature * math.sqrt(0.5)), -1) * weight[:, None]
        fisher = fisher.sign() * fisher.abs().sqrt()
        fisher = self._unit(fisher.flatten(2)).flatten(1)
        return torch.cat((hist * math.sqrt(0.74 / pool.shape[0]),
                          fisher * math.sqrt(0.26 / regions.shape[0])), 1)

    def _encode(self, images):
        x = self._images(images)
        views = torch.stack((x, x.flip((3,))), dim=1).flatten(0, 1)
        maps = self._gradient_maps(views)
        return [self._features(views, mode, maps).to(self.storage).reshape(len(x), 2, -1)
                for mode in range(4)]

    def _kernel(self, query, start, stop):
        total = None
        joint = None
        for mode, a in enumerate(query):
            b = self.bank[mode][start:stop]
            sim = (a.flatten(0, 1) @ b.flatten(0, 1).T).float()
            sim = sim.reshape(len(a), 2, len(b), 2)
            aligned = 0.5 * (sim[:, 0, :, 0] + sim[:, 1, :, 1])
            flipped = 0.5 * (sim[:, 0, :, 1] + sim[:, 1, :, 0])
            dist = torch.stack((aligned, flipped), -1).sub_(1).mul_(self.scales[mode])
            w = self.mix[mode]
            joint = dist * w if joint is None else joint.add_(dist, alpha=w)
            term = dist.exp_().mean(-1)
            total = term * w if total is None else total.add_(term, alpha=w)
        return total.mul_(0.70).add_(joint.mul_(1.45).exp_().mean(-1), alpha=0.30)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.angles = torch.arange(16, device=self.device).reshape(1, 16, 1, 1)
        self.classes, y = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(y)
        ids = np.random.default_rng(seed).permutation(n)[:3072]
        sample = self._images(X_train[ids])
        self.models = [self._learn(sample, mode) for mode in range(4)]
        del sample
        self.bank = []
        for start in range(0, n, 32):
            encoded = self._encode(X_train[start:start + 32])
            for mode, feature in enumerate(encoded):
                if start == 0:
                    self.bank.append(torch.empty((n, 2, feature.shape[-1]),
                                                 device=self.device, dtype=self.storage))
                self.bank[mode][start:start + len(feature)].copy_(feature)
        del encoded, feature
        self.scales = []
        idx = self._pick(n, 768)
        for bank in self.bank:
            subset = bank[idx, 0].float()
            dist = 1 - (subset * subset.roll(1, 0)).sum(1).mean().item()
            self.scales.append(1.55 / max(0.05, dist))
        del subset
        gram = torch.empty((n, n), device=self.device, dtype=torch.float32)
        for start in range(0, n, 384):
            stop = min(start + 384, n)
            query = [bank[start:stop] for bank in self.bank]
            for left in range(0, stop, 3072):
                right = min(left + 3072, stop)
                gram[start:stop, left:right] = self._kernel(query, left, right)
        gram.diagonal().add_(0.032)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(y, device=self.device).long()[:, None], 1)
        self.prior = target.mean(0)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.alpha = torch.cholesky_solve(target - self.prior, factor)
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=self.classes.dtype)
        output = []
        for start in range(0, len(X), 16):
            query = self._encode(X[start:start + 16])
            kernel = self._kernel(query, 0, len(self.alpha))
            output.append((kernel @ self.alpha + self.prior).argmax(1))
        return self.classes[torch.cat(output).cpu().numpy()]
