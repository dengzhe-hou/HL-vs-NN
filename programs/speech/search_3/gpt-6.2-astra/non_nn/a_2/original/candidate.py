import math

import numpy as np
import torch


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _root(x):
    return x.sign() * x.abs().sqrt()


def _delta(x):
    padded = torch.cat((x[:, :1].expand(-1, 2, -1), x,
                        x[:, -1:].expand(-1, 2, -1)), 1)
    return ((padded[:, 4:] - padded[:, :-4]) * 0.2 +
            (padded[:, 3:-1] - padded[:, 1:-3]) * 0.1)


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self):
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(torch.linspace(
            0, math.log1p(8000 / 700), 66, device=d))
        hz = torch.arange(257, device=d) * 31.25
        slope = (hz[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.filters = torch.minimum(slope[:-1], 1 - slope[1:]).clamp_min(0).T.contiguous()
        freq = torch.arange(64, device=d)
        self.dct = (math.sqrt(2 / 64) *
                    torch.cos(math.pi / 64 * (freq[:, None] + 0.5) * freq[None, :36]))
        self.dct[:, 0] /= math.sqrt(2)
        self.frame_id = torch.arange(101, device=d)
        self.grid = torch.linspace(0, 1, 96, device=d)
        times = torch.arange(0, 96, 2, device=d)[:, None]
        self.short_idx = (times + torch.tensor([-6, -3, 0, 3, 6], device=d)).clamp(0, 95)
        self.long_idx = (times + torch.tensor(
            [-12, -8, -5, -2, 0, 2, 5, 8, 12], device=d)).clamp(0, 95)
        self.band_idx = (torch.arange(14, device=d)[None, :] +
                         torch.tensor([0, 6, 12, 18], device=d)[:, None])
        shift = 0.95 * (1 - torch.exp(-(freq + 1) / 14))
        self.warps = []
        for sign in (-1, 1):
            pos = (freq + sign * shift).clamp(0, 63)
            idx = pos.long()
            self.warps.append((idx, (idx + 1).clamp_max(63), pos - idx))

    def _spectra(self, X):
        a = torch.as_tensor(np.ascontiguousarray(X), device=self.device).float()
        a.mul_(1 / 32768)
        emphasized = torch.cat((a[:, :1], a[:, 1:] - 0.96 * a[:, :-1]), 1)
        ft = torch.stft(emphasized, 512, 160, 400, self.window,
                        pad_mode="constant", return_complex=True)
        mel = (ft.abs().square().transpose(1, 2) @ self.filters).clamp_min_(1e-9).log_()

        pad = a.new_zeros(len(a), 200)
        energy = torch.cat((pad, a, pad), 1).unfold(1, 400, 160).square().mean(-1)
        peak = energy.amax(1, keepdim=True)
        floor = energy.kthvalue(12, dim=1, keepdim=True).values
        threshold = torch.maximum(peak * 0.0012, torch.minimum(4 * floor, peak * 0.032))
        active = energy > threshold.clamp_min(1e-12)
        first = torch.where(active, self.frame_id, 100).amin(1)
        last = torch.where(active, self.frame_id, 0).amax(1)
        valid = first <= last
        first = torch.where(valid, first, 0)
        last = torch.where(valid, last, 100)
        span = (last - first + 10).clamp(36, 100)
        start = torch.minimum(((first + last - span) * 0.5).clamp_min(0), 100 - span)
        pos = start[:, None] + span[:, None] * self.grid
        idx = pos.long().clamp(0, 100)
        row = torch.arange(len(a), device=a.device)[:, None]
        return torch.lerp(mel[row, idx], mel[row, (idx + 1).clamp_max(100)],
                          (pos - idx).unsqueeze(-1)), span

    def _descriptors(self, mel):
        cep = mel @ self.dct
        cep = cep - 0.82 * cep.mean(1, keepdim=True)
        dx = _delta(cep)
        frames = torch.cat((cep, dx, _delta(dx)), -1)
        bands = mel.reshape(len(mel), 96, 32, 2).mean(-1)
        short = bands - 0.65 * bands.mean(1, keepdim=True)
        short = short - short.mean(-1, keepdim=True)
        short = short[:, self.short_idx].flatten(2)

        local = bands - 0.48 * bands.mean(1, keepdim=True)
        local = local[:, self.long_idx][:, :, :, self.band_idx]
        local = local.permute(0, 1, 3, 2, 4).flatten(3)
        local = local - local.mean(-1, keepdim=True)
        return frames, short, local

    @staticmethod
    def _whitener(x, dim, ridge):
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(1e-4)
        z = (x - mean) / scale
        vals, vec = torch.linalg.eigh(z.T @ z / len(z))
        proj = vec[:, -dim:] / (vals[-dim:].clamp_min(0) + ridge).sqrt()
        matrix = (proj / scale[:, None]).contiguous()
        return matrix, -(mean @ matrix)

    @staticmethod
    def _project(x, params):
        return x @ params[0] + params[1]

    def _constants(self):
        self.prec = self.var.reciprocal()
        self.linear = (self.mu * self.prec).T.contiguous()
        self.quad = (-0.5 * self.prec.T).contiguous()
        self.offset = self.prior.log() - 0.5 * (
            self.mu.square() * self.prec + self.var.log()).sum(1)

    def _posterior(self, z):
        return (z @ self.linear + z.square() @ self.quad + self.offset).softmax(-1)

    @staticmethod
    def _centers(x, k, rng):
        k = min(len(x), k)
        centers = x[rng.choice(len(x), k, replace=False)].clone()
        for _ in range(24):
            total = torch.zeros_like(centers)
            for block in x.split(8192):
                assignment = (block @ centers.T).argmax(1)
                total.index_add_(0, assignment, block)
            centers = torch.where(total.norm(dim=1, keepdim=True) > 0,
                                  _unit(total), centers)
        return centers.T.contiguous()

    def _learn(self, X, rng):
        ids = rng.choice(len(X), min(5120, len(X)), replace=False)
        frames, shorts, locals_ = [], [], []
        for i in range(0, len(ids), 80):
            mel, _ = self._spectra(X[ids[i:i + 80]])
            f, s, local = self._descriptors(mel)
            frames.append(f[:, ::2].reshape(-1, f.size(-1)))
            shorts.append(s.reshape(-1, s.size(-1)))
            locals_.append(local[:, ::2].reshape(-1, local.size(-1)))
        z = torch.cat(frames)
        del frames
        self.frame_params = self._whitener(z, 40, 0.04)
        z = self._project(z, self.frame_params)
        k = min(len(z), 64)
        self.mu = z[rng.choice(len(z), k, replace=False)].clone()
        self.var = torch.ones_like(self.mu)
        self.prior = z.new_full((k,), 1 / k)
        for _ in range(30):
            self._constants()
            resp = self._posterior(z)
            count = resp.sum(0).clamp_min(1e-4)
            self.mu = (resp.T @ z) / count[:, None]
            self.var = ((resp.T @ z.square()) / count[:, None] -
                        self.mu.square()).clamp_min_(0.035)
            self.prior = count / count.sum()
        self._constants()
        self.first_scale = (self.prior[:, None] * self.var).rsqrt()
        self.second_scale = (2 * self.prior[:, None]).rsqrt()

        s = torch.cat(shorts)
        del shorts
        self.short_params = self._whitener(s, 72, 0.08)
        self.short_centers = self._centers(_unit(self._project(s, self.short_params)), 896, rng)
        local = torch.cat(locals_)
        del locals_
        self.local_params = self._whitener(local, 48, 0.12)
        self.local_centers = self._centers(_unit(self._project(local, self.local_params)),
                                           384, rng)

    @staticmethod
    def _dictionary(x, centers, neighbors, levels, include_max):
        sim = x @ centers
        cutoff = sim.topk(min(neighbors, sim.size(-1)), sorted=False).values.amin(
            -1, keepdim=True)
        code = (sim - cutoff + 0.018).clamp_min_(0).flatten(2)
        parts = []
        for bins in levels:
            group = code.reshape(len(x), bins, code.size(1) // bins, -1)
            pooled = group.mean(2)
            if include_max:
                pooled = torch.cat((pooled, group.amax(2)), -1)
            parts.append(_unit(pooled.sqrt()).flatten(1) / math.sqrt(bins))
        return _unit(torch.cat(parts, 1))

    def _view(self, mel, span):
        f, s, local = self._descriptors(mel)
        z = self._project(f, self.frame_params)
        prob = self._posterior(z)
        fisher = []
        for bins in (1, 3, 6):
            a = z.reshape(-1, 96 // bins, z.size(-1))
            b = prob.reshape(-1, 96 // bins, prob.size(-1))
            n = b.sum(1).unsqueeze(-1)
            total = b.transpose(1, 2) @ a
            squares = b.transpose(1, 2) @ a.square()
            first = (total - n * self.mu) * self.first_scale
            second = ((squares - 2 * total * self.mu + n * self.mu.square()) *
                      self.prec - n) * self.second_scale
            pooled = _unit(_root(torch.cat((first, second), 2).flatten(1)))
            fisher.append(pooled.reshape(len(mel), -1) / math.sqrt(bins))
        short_code = self._dictionary(_unit(self._project(s, self.short_params)),
                                      self.short_centers, 20, (1, 3, 6), True)
        local_code = self._dictionary(_unit(self._project(local, self.local_params)),
                                      self.local_centers, 10, (2, 4, 8), False)
        coarse = mel.reshape(len(mel), 24, 4, 32, 2).mean((2, 4))
        coarse = coarse - 0.75 * coarse.mean(1, keepdim=True)
        coarse = coarse - coarse.mean((1, 2), keepdim=True)
        contour = coarse.mean(2)
        shape = _unit((coarse - contour.unsqueeze(-1)).flatten(1))
        raw = _unit(torch.cat((shape, 0.28 * _unit(contour),
                               0.14 * (span[:, None] - 66) / 30), 1))
        return _unit(torch.cat(fisher, 1)), short_code, local_code, raw

    def _encode(self, X):
        mel, span = self._spectra(X)
        views = []
        for idx, nxt, weight in self.warps:
            warped = torch.lerp(mel[:, :, idx], mel[:, :, nxt], weight)
            views.append(self._view(warped, span))
        return tuple(_unit(a + b).half() for a, b in zip(*views))

    @staticmethod
    def _kernel(a, b):
        f, s, l, r = [(x @ y.T).float() for x, y in zip(a, b)]
        mix = 0.39 * f + 0.27 * s + 0.24 * l + 0.10 * r
        out = ((mix - 1) * 3.4).exp_()
        out.add_(((f - 1) * 1.7).exp_(), alpha=0.32)
        out.add_(((s - 1) * 5).exp_(), alpha=0.23)
        out.add_(((l - 1) * 6).exp_(), alpha=0.25)
        out.add_(((r - 1) * 4).exp_(), alpha=0.09)
        return out

    def _solve(self, gram, rhs):
        # Block Cholesky with half storage and single-precision Schur products.
        n = len(rhs)
        width = 1024
        diagonals = []
        for i in range(0, n, width):
            end = min(i + width, n)
            diag = gram[i:end, i:end].float()
            if i:
                prev = gram[i:end, :i].contiguous()
                diag.sub_(torch.mm(prev, prev.T, out_dtype=torch.float32))
            diag.diagonal().add_(0.16)
            factor = torch.linalg.cholesky(diag)
            diagonals.append(factor)
            for j in range(end, n, 4096):
                stop = min(n, j + 4096)
                block = gram[j:stop, i:end].float()
                if i:
                    past = gram[j:stop, :i].contiguous()
                    block.sub_(torch.mm(past, prev.T, out_dtype=torch.float32))
                    del past
                solved = torch.linalg.solve_triangular(factor, block.T, upper=False)
                gram[j:stop, i:end].copy_(solved.T)
        for k, factor in enumerate(diagonals):
            i = k * width
            end = i + len(factor)
            rhs[i:end] = torch.linalg.solve_triangular(factor, rhs[i:end], upper=False)
            for j in range(end, n, 8192):
                stop = min(n, j + 8192)
                rhs[j:stop].addmm_(gram[j:stop, i:end].float(), rhs[i:end], alpha=-1)
        for k in reversed(range(len(diagonals))):
            factor = diagonals[k]
            i = k * width
            end = i + len(factor)
            for j in range(end, n, 8192):
                stop = min(n, j + 8192)
                rhs[i:end].addmm_(gram[j:stop, i:end].T.float(), rhs[j:stop], alpha=-1)
            rhs[i:end] = torch.linalg.solve_triangular(factor.T, rhs[i:end], upper=True)
        return rhs

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self._setup()
        self._learn(X_train, np.random.default_rng(seed))
        self.bank = None
        n = len(X_train)
        for i in range(0, n, 80):
            features = self._encode(X_train[i:i + 80])
            if self.bank is None:
                self.bank = tuple(t.new_empty(n, t.size(1)) for t in features)
            for dst, src in zip(self.bank, features):
                dst[i:i + len(src)].copy_(src)
        torch.cuda.empty_cache()
        gram = torch.empty((n, n), dtype=torch.float16, device=self.device)
        for i in range(0, n, 1024):
            left = tuple(t[i:i + 1024] for t in self.bank)
            for j in range(0, i + 1, 1024):
                right = tuple(t[j:j + 1024] for t in self.bank)
                gram[i:i + 1024, j:j + 1024].copy_(self._kernel(left, right))
        labels = torch.as_tensor(y_train, device=self.device).long()
        targets = torch.zeros((n, 35), device=self.device)
        targets.scatter_(1, labels[:, None], 1)
        self.bias = targets.mean(0)
        self.coef = self._solve(gram, targets.sub_(self.bias))
        del gram
        torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        labels = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            query = self._encode(X[i:i + 1])
            score = self._kernel(query, self.bank) @ self.coef + self.bias
            labels[i] = score.argmax().item()
        return labels
