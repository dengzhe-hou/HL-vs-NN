import math

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _root(x):
    return x.sign() * x.abs().sqrt()


def _delta(x):
    pad = torch.cat((x[:, :1].expand(-1, 2, -1), x,
                     x[:, -1:].expand(-1, 2, -1)), dim=1)
    return (2 * (pad[:, 4:] - pad[:, :-4]) +
            pad[:, 3:-1] - pad[:, 1:-3]) * 0.1


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(torch.linspace(
            0, math.log1p(8000 / 700), 66, device=d))
        freq = torch.arange(257, device=d) * 31.25
        slopes = (freq[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.mel = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        bands = torch.arange(64, device=d)
        self.dct = math.sqrt(2 / 64) * torch.cos(
            math.pi / 64 * (bands[:, None] + 0.5) * bands[None, :36])
        self.dct[:, 0] /= math.sqrt(2)
        self.frame_ids = torch.arange(101, device=d)
        self.timeline = torch.linspace(0, 1, 96, device=d)
        times = torch.arange(0, 96, 2, device=d)
        self.patch_indices = [
            (times[:, None] + torch.tensor(offsets, device=d)).clamp(0, 95)
            for offsets in ((-6, -3, 0, 3, 6), (-15, -10, -5, 0, 5, 10, 15))
        ]
        shift = 1.05 * (1 - torch.exp(-(bands + 1) / 14))
        self.warps = []
        for direction in (-1, 1):
            pos = (bands + direction * shift).clamp(0, 63)
            idx = pos.long()
            self.warps.append((idx, (idx + 1).clamp_max(63), pos - idx))
        phase = (times.float() + 1) / 96
        centers = (torch.arange(5, device=d) + 0.5) / 5
        self.phase_targets = (-0.5 * ((phase[:, None] - centers) / 0.135)
                              .square()).softmax(1)
        centers = (torch.arange(8, device=d) + 0.5) / 8
        self.local_pool = (-0.5 * ((centers[:, None] - phase) / 0.095)
                           .square()).softmax(1)

    def _spectra(self, X):
        a = torch.as_tensor(np.ascontiguousarray(X), device=self.device).float()
        a.mul_(1 / 32768)
        emph = torch.cat((a[:, :1], a[:, 1:] - 0.96 * a[:, :-1]), 1)
        spec = torch.stft(emph, 512, 160, 400, self.window,
                          pad_mode="constant", return_complex=True)
        mel = (spec.abs().square().transpose(1, 2) @ self.mel.T)
        mel.clamp_min_(1e-9).log_()

        zero = a.new_zeros(len(a), 200)
        energy = torch.cat((zero, a, zero), 1).unfold(1, 400, 160).square().mean(-1)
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
        pos = start[:, None] + span[:, None] * self.timeline
        lo = pos.long().clamp(0, 100)
        row = torch.arange(len(a), device=self.device)[:, None]
        aligned = torch.lerp(mel[row, lo], mel[row, (lo + 1).clamp_max(100)],
                             (pos - lo).unsqueeze(-1))
        return aligned, span

    def _descriptors(self, mel):
        cep = mel @ self.dct
        cep = cep - 0.82 * cep.mean(1, keepdim=True)
        velocity = _delta(cep)
        frames = torch.cat((cep, velocity, _delta(velocity)), -1)
        band = mel.reshape(len(mel), 96, 32, 2).mean(-1)
        band = band - 0.65 * band.mean(1, keepdim=True)
        band = band - band.mean(-1, keepdim=True)
        return [frames] + [band[:, idx].flatten(2) for idx in self.patch_indices]

    @staticmethod
    def _whitener(x, dim, ridge):
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(1e-4)
        z = (x - mean) / scale
        values, vectors = torch.linalg.eigh(z.T @ z / len(z))
        matrix = vectors[:, -dim:] / (values[-dim:].clamp_min(0) + ridge).sqrt()
        matrix = (matrix / scale[:, None]).contiguous()
        return matrix, -(mean @ matrix)

    @staticmethod
    def _project(x, params):
        matrix, bias = params
        return x @ matrix + bias

    def _constants(self):
        self.prec = self.var.reciprocal()
        self.linear = (self.mu * self.prec).T.contiguous()
        self.quad = (-0.5 * self.prec.T).contiguous()
        self.offset = self.prior.log() - 0.5 * (
            self.mu.square() * self.prec + self.var.log()).sum(1)

    def _posterior(self, z):
        return (z @ self.linear + z.square() @ self.quad + self.offset).softmax(-1)

    def _learn(self, X, rng):
        ids = rng.choice(len(X), min(5120, len(X)), replace=False)
        samples = [[], [], []]
        for i in range(0, len(ids), 96):
            mel, _ = self._spectra(X[ids[i:i + 96]])
            desc = self._descriptors(mel)
            desc[0] = desc[0][:, ::2]
            for pieces, x in zip(samples, desc):
                pieces.append(x.flatten(0, 1))
        self.params = []
        self.centers = []
        for stream, (pieces, dim, ridge) in enumerate(zip(
                samples, (40, 64, 80), (0.04, 0.08, 0.12))):
            x = torch.cat(pieces)
            pieces.clear()
            params = self._whitener(x, dim, ridge)
            self.params.append(params)
            z = self._project(x, params)
            del x
            if stream == 0:
                k = min(64, len(z))
                self.mu = z[rng.choice(len(z), k, replace=False)].clone()
                self.var = torch.ones_like(self.mu)
                self.prior = z.new_full((k,), 1 / k)
                z2 = z.square()
                for _ in range(27):
                    self._constants()
                    resp = self._posterior(z)
                    count = resp.sum(0).clamp_min(1e-4)
                    self.mu = (resp.T @ z) / count[:, None]
                    self.var = ((resp.T @ z2) / count[:, None] -
                                self.mu.square()).clamp_min(0.035)
                    self.prior = count / count.sum()
                self._constants()
                self.first_scale = (self.prior[:, None] * self.var).rsqrt()
                self.second_scale = (2 * self.prior[:, None]).rsqrt()
                del resp, z2
            else:
                z = _unit(z)
                k = min(1024 if stream == 1 else 1536, len(z))
                centers = z[rng.choice(len(z), k, replace=False)].clone()
                for _ in range(22):
                    sums = torch.zeros_like(centers)
                    lookup = centers.T.half().contiguous()
                    for block in z.split(4096):
                        assignment = (block.half() @ lookup).argmax(1)
                        sums.index_add_(0, assignment, block)
                    centers = torch.where(sums.norm(dim=1, keepdim=True) > 0,
                                          _unit(sums), centers)
                self.centers.append(centers.T.contiguous())

    def _codes(self, desc):
        codes = []
        for x, params, centers in zip(desc[1:], self.params[1:], self.centers):
            p = _unit(self._project(x, params))
            similarity = p @ centers
            cutoff = similarity.topk(min(24, centers.size(1)), sorted=False).values.amin(
                -1, keepdim=True)
            codes.append((similarity - cutoff + 0.026).clamp_min_(0))
        return codes

    @staticmethod
    def _local_design(codes):
        return torch.cat([_unit(code) for code in codes], dim=-1)

    def _learn_local(self, X, y, rng):
        size = sum(center.size(1) for center in self.centers)
        gram = torch.zeros(size, size, device=self.device)
        cross = gram.new_zeros(size, 175)
        mass = gram.new_zeros(size)
        target_mass = gram.new_zeros(175)
        order = rng.permutation(len(X))
        count = 0
        for i in range(0, len(X), 128):
            idx = order[i:i + 128]
            mel, _ = self._spectra(X[idx])
            left, right, frac = self.warps[(i // 128) % 2]
            mel = torch.lerp(mel[:, :, left], mel[:, :, right], frac)
            codes = self._codes(self._descriptors(mel))
            design = self._local_design(codes)[:, ::3].flatten(0, 1)
            labels = y[torch.as_tensor(idx, device=self.device)]
            target = (labels[:, None, :, None] *
                      self.phase_targets[None, ::3, None, :]).reshape(-1, 175)
            half = design.half()
            gram.add_((half.T @ half).float())
            cross.addmm_(design.T, target)
            mass.add_(design.sum(0))
            target_mass.add_(target.sum(0))
            count += len(design)
        self.local_mean = mass / count
        gram.addr_(mass, self.local_mean, alpha=-1)
        cross.addr_(self.local_mean, target_mass, alpha=-1)
        gram.diagonal().add_(12)
        self.local_coef = torch.cholesky_solve(cross, torch.linalg.cholesky(gram))
        self.local_bias = -(self.local_mean @ self.local_coef)
        class_mass = y.mean(0).clamp_min(1 / len(y))
        self.local_scale = class_mass.pow(-0.48).repeat_interleave(5)

    def _view(self, mel, span):
        desc = self._descriptors(mel)
        z = self._project(desc[0], self.params[0])
        prob = self._posterior(z)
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
            part = _unit(_root(torch.cat((first, second), 2).flatten(1)))
            fv.append(part.reshape(len(mel), -1) / math.sqrt(bins))
        fisher = _unit(torch.cat(fv, 1))

        codes = self._codes(desc)
        parts = []
        for code in codes:
            for bins in (1, 3, 6):
                grouped = code.reshape(len(mel), bins, 48 // bins, -1)
                pooled = (0.65 * grouped.mean(2) +
                          0.35 * grouped.amax(2)).sqrt()
                parts.append(_unit(pooled).flatten(1) / math.sqrt(bins))
        dictionary = _unit(torch.cat(parts, 1))

        evidence = (self._local_design(codes) @ self.local_coef +
                    self.local_bias) * self.local_scale
        pooled = self.local_pool @ evidence
        local = _unit(torch.cat((pooled.flatten(1),
                                 0.55 * _unit(_root(pooled).flatten(1)) *
                                 pooled.flatten(1).norm(dim=1, keepdim=True)), 1))

        coarse = mel.reshape(len(mel), 24, 4, 32, 2).mean((2, 4))
        coarse = coarse - 0.75 * coarse.mean(1, keepdim=True)
        coarse = coarse - coarse.mean((1, 2), keepdim=True)
        envelope = _unit(coarse.mean(2))
        shape = _unit((coarse - coarse.mean(2, keepdim=True)).flatten(1))
        raw = _unit(torch.cat((shape, 0.28 * envelope,
                               0.14 * (span[:, None] - 66) / 30), 1))
        return fisher, dictionary, local, raw

    def _encode(self, X):
        mel, span = self._spectra(X)
        views = []
        for left, right, frac in self.warps:
            warped = torch.lerp(mel[:, :, left], mel[:, :, right], frac)
            views.append(self._view(warped, span))
        return tuple(_unit(a + b).half() for a, b in zip(*views))

    @staticmethod
    def _kernel(a, b):
        f, p, l, r = [(x @ y.T).float() for x, y in zip(a, b)]
        out = (0.39 * f + 0.32 * p + 0.17 * l + 0.12 * r - 1).mul_(3.7).exp_()
        out.add_((f - 1).mul_(1.7).exp_(), alpha=0.28)
        out.add_((p - 1).mul_(4.5).exp_(), alpha=0.25)
        out.add_((l - 1).mul_(3.2).exp_(), alpha=0.24)
        out.add_((r - 1).mul_(4).exp_(), alpha=0.09)
        return out

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self._setup()
        rng = np.random.default_rng(seed)
        n = len(X_train)
        labels = torch.as_tensor(y_train, device=self.device).long()
        targets = torch.zeros(n, 35, device=self.device)
        targets.scatter_(1, labels[:, None], 1)
        self._learn(X_train, rng)
        self._learn_local(X_train, targets, rng)
        self.bank = None
        for i in range(0, n, 96):
            view = self._encode(X_train[i:i + 96])
            if self.bank is None:
                self.bank = tuple(t.new_empty((n, t.size(1))) for t in view)
            for dst, src in zip(self.bank, view):
                dst[i:i + len(src)].copy_(src)
        torch.cuda.empty_cache()

        kernel = torch.empty(n, n, device=self.device, dtype=torch.float16)
        tile = 1024
        for i in range(0, n, tile):
            left = tuple(t[i:i + tile] for t in self.bank)
            for j in range(0, i + 1, tile):
                right = tuple(t[j:j + tile] for t in self.bank)
                block = self._kernel(left, right).half()
                kernel[i:i + tile, j:j + tile].copy_(block)
                if j != i:
                    kernel[j:j + tile, i:i + tile].copy_(block.T)

        self.bias = targets.mean(0)
        residual = targets - self.bias
        direction = residual.clone()
        solution = torch.zeros_like(residual)
        norm = residual.square().sum(0)
        initial = norm.clone()
        product = torch.empty_like(residual)
        for _ in range(220):
            for i in range(0, n, 512):
                product[i:i + 512] = kernel[i:i + 512].float() @ direction
            product.add_(direction, alpha=0.22)
            product.sub_(product.mean(0))
            step = norm / (direction * product).sum(0).clamp_min(1e-24)
            solution.add_(direction * step)
            residual.sub_(product * step)
            residual.sub_(residual.mean(0))
            new_norm = residual.square().sum(0)
            if bool((new_norm <= initial * 3e-9).all()):
                break
            direction.mul_(new_norm / norm.clamp_min(1e-24)).add_(residual)
            direction.sub_(direction.mean(0))
            norm = new_norm

        self.coef = solution - solution.mean(0)
        for i in range(0, n, 512):
            product[i:i + 512] = kernel[i:i + 512].float() @ self.coef
        self.bias.sub_(product.mean(0))
        del kernel
        torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            query = self._encode(X[i:i + 1])
            scores = self._kernel(query, self.bank) @ self.coef + self.bias
            result[i] = scores.argmax(1).item()
        return result
