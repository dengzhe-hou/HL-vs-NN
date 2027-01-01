import math

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _root(x):
    return x.sign() * x.abs().sqrt()


def _delta(x):
    padded = torch.cat((x[:, :1].expand(-1, 2, -1), x,
                        x[:, -1:].expand(-1, 2, -1)), dim=1)
    return (2 * (padded[:, 4:] - padded[:, :-4]) +
            padded[:, 3:-1] - padded[:, 1:-3]) * 0.1


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(torch.linspace(
            0, math.log1p(8000 / 700), 66, device=d))
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.mel_filters = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        bands = torch.arange(64, device=d)
        self.dct = math.sqrt(2 / 64) * torch.cos(
            math.pi / 64 * (bands[:, None] + 0.5) * bands[None, :36])
        self.dct[:, 0] /= math.sqrt(2)
        self.timeline = torch.linspace(0, 1, 96, device=d)
        self.frame_ids = torch.arange(101, device=d)
        times = torch.arange(0, 96, 2, device=d)
        offsets = torch.tensor([-6, -3, 0, 3, 6], device=d)
        self.patch_ids = (times[:, None] + offsets).clamp(0, 95)
        shift = 0.95 * (1 - torch.exp(-(bands + 1) / 14))
        self.warps = []
        for direction in (-1, 1):
            pos = (bands + direction * shift).clamp(0, 63)
            lo = pos.long()
            self.warps.append((lo, (lo + 1).clamp_max(63), pos - lo))
        t = (torch.arange(48, device=d) + 0.5) / 48
        pools = []
        for count in (1, 3, 7):
            centers = (torch.arange(count, device=d) + 0.5) / count
            weights = (1 - (t - centers[:, None]).abs() * count * 0.85).clamp_min(0)
            pools.append(weights / weights.sum(1, keepdim=True))
        self.temporal_pool = torch.cat(pools)

    def _spectra(self, X):
        a = torch.as_tensor(np.ascontiguousarray(X), device=self.device).float()
        a *= 1 / 32768
        pre = torch.cat((a[:, :1], a[:, 1:] - 0.96 * a[:, :-1]), 1)
        fft = torch.stft(pre, 512, 160, 400, self.window, pad_mode="constant",
                         return_complex=True)
        mel = (fft.abs().square().transpose(1, 2) @
               self.mel_filters.T).clamp_min_(1e-9).log_()
        pad = a.new_zeros((len(a), 200))
        energy = torch.cat((pad, a, pad), 1).unfold(1, 400, 160).square().mean(-1)
        peak = energy.amax(1, keepdim=True)
        floor = energy.kthvalue(12, dim=1, keepdim=True).values
        threshold = torch.maximum(peak * 0.0015, torch.minimum(4 * floor, peak * 0.035))
        active = energy > threshold.clamp_min(1e-12)
        first = torch.where(active, self.frame_ids, 100).amin(1)
        last = torch.where(active, self.frame_ids, 0).amax(1)
        valid = last >= first
        first = torch.where(valid, first, 0)
        last = torch.where(valid, last, 100)
        span = (last - first + 10).clamp(36, 100)
        start = torch.minimum(((first + last - span) * 0.5).clamp_min(0), 100 - span)
        position = start[:, None] + span[:, None] * self.timeline
        lo = position.long().clamp(0, 100)
        row = torch.arange(len(a), device=a.device)[:, None]
        aligned = torch.lerp(mel[row, lo], mel[row, (lo + 1).clamp_max(100)],
                             (position - lo).unsqueeze(-1))
        return aligned, span.float()

    def _descriptors(self, mel):
        cep = mel @ self.dct
        cep = cep - 0.82 * cep.mean(1, keepdim=True)
        velocity = _delta(cep)
        frames = torch.cat((cep, velocity, _delta(velocity)), -1)
        band = mel.reshape(len(mel), 96, 32, 2).mean(-1)
        band = band - 0.65 * band.mean(1, keepdim=True)
        band = band - band.mean(-1, keepdim=True)
        return frames, band[:, self.patch_ids].flatten(2)

    @staticmethod
    def _whitener(x, dim, ridge):
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(1e-4)
        z = (x - mean) / scale
        vals, vecs = torch.linalg.eigh(z.T @ z / len(z))
        mat = vecs[:, -dim:] / (vals[-dim:].clamp_min(0) + ridge).sqrt()
        mat = (mat / scale[:, None]).contiguous()
        return mat, mean @ mat

    @staticmethod
    def _project(x, params):
        mat, bias = params
        return x @ mat - bias

    @staticmethod
    def _constants(mu, var, prior):
        prec = var.reciprocal()
        return ((mu * prec).T.contiguous(), (-0.5 * prec.T).contiguous(),
                prior.log() - 0.5 * (mu.square() * prec + var.log()).sum(-1))

    @staticmethod
    def _scores(x, constants):
        linear, quadratic, bias = constants
        return x @ linear + x.square() @ quadratic + bias

    def _learn(self, X, y, rng):
        ids = rng.choice(len(X), min(5120, len(X)), replace=False)
        frames, patches = [], []
        for i in range(0, len(ids), 96):
            mel, _ = self._spectra(X[ids[i:i + 96]])
            f, p = self._descriptors(mel)
            frames.append(f[:, ::2].reshape(-1, f.size(-1)))
            patches.append(p.flatten(0, 1))
        f = torch.cat(frames)
        p = torch.cat(patches)
        del frames, patches
        self.frame_params = self._whitener(f, 40, 0.04)
        self.patch_params = self._whitener(p, 64, 0.08)
        z = self._project(f, self.frame_params)
        k = min(64, len(z))
        mu = z[rng.choice(len(z), k, replace=False)].clone()
        var = torch.ones_like(mu)
        prior = z.new_full((k,), 1 / k)
        z2 = z.square()
        for _ in range(28):
            linear, quad, offset = self._constants(mu, var, prior)
            resp = (z @ linear + z2 @ quad + offset).softmax(-1)
            n = resp.sum(0).clamp_min(1e-4)
            mu = resp.T @ z / n[:, None]
            var = (resp.T @ z2 / n[:, None] - mu.square()).clamp_min(0.035)
            prior = n / n.sum()
        self.gmm = self._constants(mu, var, prior)
        self.mu = mu
        self.prec = var.reciprocal()
        self.first_scale = (prior[:, None] * var).rsqrt()
        self.second_scale = (2 * prior[:, None]).rsqrt()
        p = _unit(self._project(p, self.patch_params))
        k = min(768, len(p))
        centers = p[rng.choice(len(p), k, replace=False)].clone()
        for _ in range(22):
            sums = torch.zeros_like(centers)
            for block in p.split(8192):
                assignment = (block @ centers.T).argmax(1)
                sums.index_add_(0, assignment, block)
            centers = torch.where(sums.norm(dim=1, keepdim=True) > 0,
                                  _unit(sums), centers)
        self.centers = centers.T.contiguous()
        self._learn_states(X, y, rng)

    def _learn_states(self, X, y, rng):
        # Each word contributes six temporally localized acoustic states.
        # Overlapping training intervals allow variation in phoneme duration.
        means, variances, priors = [], [], []
        self.mixtures = 8
        for label in np.unique(y):
            ids = np.flatnonzero(y == label)
            ids = rng.choice(ids, min(1200, len(ids)), replace=False)
            blocks = []
            for start in range(0, len(ids), 96):
                mel, _ = self._spectra(X[ids[start:start + 96]])
                _, patch = self._descriptors(mel)
                blocks.append(self._project(patch, self.patch_params)[..., -40:])
            patches = torch.cat(blocks)
            for s in range(6):
                z = patches[:, max(0, 8 * s - 2):min(48, 8 * s + 10)].reshape(-1, 40)
                z2 = z.square()
                k = self.mixtures
                mu = z[rng.choice(len(z), k, replace=len(z) < k)].clone()
                base = z.var(0, unbiased=False).clamp_min(0.15)
                var = base.expand_as(mu)
                prior = z.new_full((k,), 1 / k)
                for _ in range(16):
                    linear, quad, bias = self._constants(mu, var, prior)
                    resp = (z @ linear + z2 @ quad + bias).softmax(-1)
                    n = resp.sum(0).clamp_min(1e-4)
                    mu = resp.T @ z / n[:, None]
                    empirical = resp.T @ z2 / n[:, None] - mu.square()
                    var = (0.85 * empirical + 0.15 * base).clamp_min(0.09)
                    prior = (n + 1) / (n.sum() + k)
                means.append(mu)
                variances.append(var)
                priors.append(prior)
        self.states = self._constants(torch.cat(means), torch.cat(variances),
                                      torch.cat(priors))

    def _encode_view(self, mel, span):
        frames, patches = self._descriptors(mel)
        z = self._project(frames, self.frame_params)
        prob = self._scores(z, self.gmm).softmax(-1)
        fv = []
        for bins in (1, 3, 6):
            a = z.reshape(-1, 96 // bins, z.size(-1))
            b = prob.reshape(-1, 96 // bins, prob.size(-1))
            n = b.sum(1).unsqueeze(-1)
            s = b.transpose(1, 2) @ a
            t = b.transpose(1, 2) @ a.square()
            first = (s - n * self.mu) * self.first_scale
            second = ((t - 2 * s * self.mu + n * self.mu.square()) *
                      self.prec - n) * self.second_scale
            pooled = _unit(_root(torch.cat((first, second), 2).flatten(1)))
            fv.append(pooled.reshape(len(mel), -1) / math.sqrt(bins))
        fisher = _unit(torch.cat(fv, 1))

        projected = self._project(patches, self.patch_params)
        similarity = _unit(projected) @ self.centers
        cutoff = similarity.topk(min(20, similarity.size(-1))).values[..., -1:]
        code = (similarity - cutoff + 0.025).clamp_min(0)
        parts = []
        for bins in (1, 3, 6):
            grouped = code.reshape(len(mel), bins, 48 // bins, -1)
            pooled = torch.cat((grouped.mean(2).sqrt(), grouped.amax(2).sqrt()), -1)
            parts.append(_unit(pooled).flatten(1) / math.sqrt(bins))
        dictionary = _unit(torch.cat(parts, 1))

        scores = self._scores(projected[..., -40:], self.states)
        scores = scores.reshape(len(mel), 48, -1, self.mixtures).logsumexp(-1)
        posterior = (scores * 0.60).softmax(-1)
        acoustic = _unit((self.temporal_pool @ posterior).clamp_min(0).sqrt())
        acoustic = _unit(torch.cat([block.flatten(1) / math.sqrt(block.size(1))
                                    for block in acoustic.split((1, 3, 7), 1)], 1))

        coarse = mel.reshape(len(mel), 24, 4, 32, 2).mean((2, 4))
        coarse = coarse - 0.75 * coarse.mean(1, keepdim=True)
        coarse = coarse - coarse.mean((1, 2), keepdim=True)
        envelope = _unit(coarse.mean(2))
        shape = _unit((coarse - coarse.mean(2, keepdim=True)).flatten(1))
        raw = _unit(torch.cat((shape, 0.28 * envelope,
                               0.14 * (span[:, None] - 66) / 30), 1))
        return fisher, dictionary, raw, acoustic

    def _encode(self, X):
        mel, span = self._spectra(X)
        views = []
        for lo, hi, fraction in self.warps:
            warped = torch.lerp(mel[:, :, lo], mel[:, :, hi], fraction)
            views.append(self._encode_view(warped, span))
        return tuple(_unit(a + b).half() for a, b in zip(*views))

    @staticmethod
    def _kernel(a, b):
        f, p, r, s = [(x @ y.T).float().sub_(1) for x, y in zip(a, b)]
        out = (1.50 * f + 1.15 * p + 0.50 * r + 0.75 * s).exp_()
        out.add_((f * 1.7).exp_(), alpha=0.32)
        out.add_((p * 5).exp_(), alpha=0.28)
        out.add_((r * 4).exp_(), alpha=0.10)
        out.add_((s * 6).exp_(), alpha=0.32)
        return out

    def _solve(self, kernel, labels):
        n = len(labels)
        target = torch.zeros((n, 35), device=self.device)
        target.scatter_(1, labels[:, None], 1)
        self.bias = target.mean(0)
        # Solve on the mean-zero subspace to fit an unpenalized intercept.
        residual = target - self.bias
        direction = residual.clone()
        solution = torch.zeros_like(target)
        norm = residual.square().sum(0)
        initial = norm.clone()
        product = torch.empty_like(target)
        for _ in range(240):
            for i in range(0, n, 512):
                product[i:i + 512] = kernel[i:i + 512].float() @ direction
            product.sub_(product.mean(0))
            product.add_(direction, alpha=0.20)
            step = norm / (direction * product).sum(0).clamp_min(1e-24)
            solution.add_(direction * step)
            residual.sub_(product * step)
            next_norm = residual.square().sum(0)
            if bool((next_norm <= initial * 2e-9).all()):
                break
            direction.mul_(next_norm / norm.clamp_min(1e-24)).add_(residual)
            direction.sub_(direction.mean(0))
            norm = next_norm
        self.coef = solution - solution.mean(0)
        for i in range(0, n, 512):
            product[i:i + 512] = kernel[i:i + 512].float() @ self.coef
        self.bias = self.bias - product.mean(0)

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self._setup()
        rng = np.random.default_rng(seed)
        self.bank = None
        self._learn(X_train, y_train, rng)
        n = len(y_train)
        for i in range(0, n, 96):
            view = self._encode(X_train[i:i + 96])
            if self.bank is None:
                self.bank = tuple(x.new_empty((n, x.size(1))) for x in view)
            for dst, src in zip(self.bank, view):
                dst[i:i + len(src)].copy_(src)

        torch.cuda.empty_cache()
        kernel = torch.empty((n, n), device=self.device, dtype=torch.float16)
        tile = 1024
        for i in range(0, n, tile):
            left = tuple(x[i:i + tile] for x in self.bank)
            for j in range(0, i + 1, tile):
                right = tuple(x[j:j + tile] for x in self.bank)
                block = self._kernel(left, right).half()
                kernel[i:i + tile, j:j + tile].copy_(block)
                if i != j:
                    kernel[j:j + tile, i:i + tile].copy_(block.T)
        labels = torch.as_tensor(y_train, device=self.device).long()
        self._solve(kernel, labels)
        del kernel
        torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            query = self._encode(X[i:i + 1])
            score = self._kernel(query, self.bank) @ self.coef + self.bias
            labels[i] = score.argmax(1).item()
        return labels
