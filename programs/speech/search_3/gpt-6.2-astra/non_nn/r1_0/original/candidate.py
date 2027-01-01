import math

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _delta(x):
    left = torch.cat((x[:, :1].expand(-1, 2, -1), x), dim=1)
    right = torch.cat((x, x[:, -1:].expand(-1, 2, -1)), dim=1)
    return (2 * (right[:, 2:] - left[:, :-2]) +
            right[:, 1:-1] - left[:, 1:-1]) * 0.1


def _signed_root(x):
    return x.sign() * x.abs().sqrt()


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(torch.linspace(
            0, math.log1p(8000 / 700), 66, device=d))
        frequencies = torch.arange(257, device=d) * 31.25
        slopes = (frequencies[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.mel = torch.minimum(slopes[:-1], 1 - slopes[1:]).clamp_min(0)
        i = torch.arange(64, device=d)
        self.dct = (math.sqrt(2 / 64) *
                    torch.cos(math.pi / 64 * (i[:, None] + 0.5) * i[None, :36]))
        self.dct[:, 0] /= math.sqrt(2)
        self.timeline = torch.linspace(0, 1, 96, device=d)
        self.frame_ids = torch.arange(101, device=d)
        self.patch_offsets = torch.tensor([-6, -3, 0, 3, 6], device=d)

    def _spectra(self, X):
        a = torch.as_tensor(np.ascontiguousarray(X), device=self.device).float()
        a *= 1 / 32768
        emphasized = torch.cat((a[:, :1], a[:, 1:] - 0.96 * a[:, :-1]), 1)
        spectrum = torch.stft(emphasized, 512, 160, 400, self.window,
                              pad_mode="constant", return_complex=True)
        power = spectrum.abs().square().transpose(1, 2)
        mel = power @ self.mel.T
        logmel = mel.clamp_min(1e-9).log()

        padded = torch.cat((a.new_zeros((len(a), 200)), a,
                            a.new_zeros((len(a), 200))), 1)
        energy = padded.unfold(1, 400, 160).square().mean(-1)
        peak = energy.amax(1, keepdim=True)
        floor = energy.kthvalue(12, dim=1, keepdim=True).values
        threshold = torch.maximum(peak * 0.0015,
                                  torch.minimum(4 * floor, peak * 0.035))
        active = energy > threshold.clamp_min(1e-12)
        first = torch.where(active, self.frame_ids, 100).amin(1)
        last = torch.where(active, self.frame_ids, 0).amax(1)
        valid = last >= first
        first = torch.where(valid, first, 0)
        last = torch.where(valid, last, 100)
        center = 0.5 * (first + last)
        span = (last - first + 10).clamp(36, 100)
        start = torch.minimum((center - span * 0.5).clamp_min(0), 100 - span)
        position = start[:, None] + span[:, None] * self.timeline
        lo = position.long().clamp(0, 100)
        row = torch.arange(len(a), device=a.device)[:, None]
        aligned = torch.lerp(logmel[row, lo], logmel[row, (lo + 1).clamp_max(100)],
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
        times = torch.arange(0, 96, 2, device=mel.device)
        indices = (times[:, None] + self.patch_offsets).clamp(0, 95)
        patches = band[:, indices].flatten(2)
        return frames, patches

    def _whitener(self, x, dim, ridge):
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(1e-4)
        z = (x - mean) / scale
        values, vectors = torch.linalg.eigh(z.T @ z / len(z))
        transform = vectors[:, -dim:] / (values[-dim:].clamp_min(0) + ridge).sqrt()
        return mean, scale, transform.contiguous()

    @staticmethod
    def _project(x, params):
        mean, scale, transform = params
        return ((x - mean) / scale) @ transform

    def _gmm_constants(self):
        self.prec = self.var.reciprocal()
        self.linear = (self.mu * self.prec).T.contiguous()
        self.quadratic = (-0.5 * self.prec.T).contiguous()
        self.offset = self.prior.log() - 0.5 * (
            self.mu.square() * self.prec + self.var.log()).sum(1)

    def _posterior(self, z):
        return (z @ self.linear + z.square() @ self.quadratic +
                self.offset).softmax(-1)

    def _learn(self, X, rng):
        ids = rng.choice(len(X), min(4608, len(X)), replace=False)
        frames, patches = [], []
        for i in range(0, len(ids), 96):
            mel, _ = self._spectra(X[ids[i:i + 96]])
            f, p = self._descriptors(mel)
            frames.append(f[:, ::2].reshape(-1, f.size(-1)))
            patches.append(p.reshape(-1, p.size(-1)))
        f = torch.cat(frames)
        p = torch.cat(patches)
        self.frame_params = self._whitener(f, 40, 0.04)
        self.patch_params = self._whitener(p, 64, 0.08)
        z = self._project(f, self.frame_params)
        k = min(64, len(z))
        self.mu = z[rng.choice(len(z), k, replace=False)].clone()
        self.var = torch.ones_like(self.mu)
        self.prior = z.new_full((k,), 1 / k)
        for _ in range(27):
            self._gmm_constants()
            resp = self._posterior(z)
            count = resp.sum(0).clamp_min(1e-4)
            self.mu = (resp.T @ z) / count[:, None]
            self.var = ((resp.T @ z.square()) / count[:, None] -
                        self.mu.square()).clamp_min(0.035)
            self.prior = count / count.sum()
        self._gmm_constants()
        self.first_scale = (self.prior[:, None] * self.var).rsqrt()
        self.second_scale = (2 * self.prior[:, None]).rsqrt()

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

    def _encode_view(self, mel, span):
        frames, patches = self._descriptors(mel)
        z = self._project(frames, self.frame_params)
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
            pooled = _unit(_signed_root(torch.cat((first, second), 2).flatten(1)))
            fv.append(pooled.reshape(len(mel), -1) / math.sqrt(bins))
        fisher = _unit(torch.cat(fv, 1))

        p = _unit(self._project(patches, self.patch_params))
        similarity = p @ self.centers
        cutoff = similarity.topk(min(20, similarity.size(-1)), sorted=True).values[..., -1:]
        code = (similarity - cutoff + 0.025).clamp_min(0)
        parts = []
        for bins in (1, 3, 6):
            grouped = code.reshape(len(mel), bins, 48 // bins, -1)
            pooled = torch.cat((grouped.mean(2).sqrt(), grouped.amax(2).sqrt()), -1)
            parts.append(_unit(pooled).flatten(1) / math.sqrt(bins))
        dictionary = _unit(torch.cat(parts, 1))

        coarse = mel.reshape(len(mel), 24, 4, 32, 2).mean((2, 4))
        coarse = coarse - 0.75 * coarse.mean(1, keepdim=True)
        coarse = coarse - coarse.mean((1, 2), keepdim=True)
        contour = coarse.mean(2)
        envelope = _unit(contour)
        shape = _unit((coarse - coarse.mean(2, keepdim=True)).flatten(1))
        raw = _unit(torch.cat((shape, 0.28 * envelope,
                               0.14 * (span[:, None] - 66) / 30), 1))
        return fisher, dictionary, raw

    def _encode(self, X):
        mel, span = self._spectra(X)
        bands = torch.arange(64, device=mel.device).float()
        shift = 0.85 * (1 - torch.exp(-(bands + 1) / 14))
        views = []
        for direction in (-1, 1):
            pos = (bands + direction * shift).clamp(0, 63)
            idx = pos.long()
            warped = torch.lerp(mel[:, :, idx], mel[:, :, (idx + 1).clamp_max(63)],
                                pos - idx)
            views.append(self._encode_view(warped, span))
        return tuple(_unit(a + b).half() for a, b in zip(*views))

    @staticmethod
    def _kernel(a, b):
        f = (a[0] @ b[0].T).float()
        p = (a[1] @ b[1].T).float()
        r = (a[2] @ b[2].T).float()
        out = (0.48 * f + 0.37 * p + 0.15 * r - 1).mul_(3.6).exp_()
        out.add_((f - 1).mul_(1.7).exp_(), alpha=0.35)
        out.add_((p - 1).mul_(5).exp_(), alpha=0.30)
        out.add_((r - 1).mul_(4).exp_(), alpha=0.12)
        return out

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self._setup()
        rng = np.random.default_rng(seed)
        self._learn(X_train, rng)
        n = len(X_train)
        self.bank = None
        for i in range(0, n, 96):
            v = self._encode(X_train[i:i + 96])
            if self.bank is None:
                self.bank = tuple(t.new_empty((n, t.size(1))) for t in v)
            for dst, src in zip(self.bank, v):
                dst[i:i + len(src)].copy_(src)

        kernel = torch.empty((n, n), device=self.device, dtype=torch.float16)
        tile = 1024
        for i in range(0, n, tile):
            left = tuple(t[i:i + tile] for t in self.bank)
            for j in range(0, i + 1, tile):
                right = tuple(t[j:j + tile] for t in self.bank)
                block = self._kernel(left, right).half()
                kernel[i:i + tile, j:j + tile].copy_(block)
                if j != i:
                    kernel[j:j + tile, i:i + tile].copy_(block.T)

        labels = torch.as_tensor(y_train, device=self.device).long()
        targets = torch.zeros((n, 35), device=self.device)
        targets.scatter_(1, labels[:, None], 1)
        self.bias = targets.mean(0)
        residual = targets - self.bias
        direction = residual.clone()
        solution = torch.zeros_like(residual)
        norm = residual.square().sum(0)
        initial = norm.clone()
        product = torch.empty_like(residual)
        for _ in range(240):
            for i in range(0, n, 512):
                product[i:i + 512] = kernel[i:i + 512].float() @ direction
            product.add_(direction, alpha=0.22)
            step = norm / (direction * product).sum(0).clamp_min(1e-24)
            solution.add_(direction * step)
            residual.sub_(product * step)
            next_norm = residual.square().sum(0)
            if bool((next_norm <= initial * 2e-9).all()):
                break
            direction.mul_(next_norm / norm.clamp_min(1e-24)).add_(residual)
            norm = next_norm
        self.coef = solution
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
