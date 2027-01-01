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
        freq = torch.arange(257, device=d) * 31.25
        ramps = (freq[None] - edges[:-1, None]) / edges.diff()[:, None]
        self.mel = torch.minimum(ramps[:-1], 1 - ramps[1:]).clamp_min(0)
        self.bands = torch.arange(64, device=d, dtype=torch.float32)
        self.warp_profile = 1 - (-(self.bands + 1) / 14).exp()
        self.dct = (math.sqrt(2 / 64) *
                    torch.cos(math.pi / 64 * (self.bands[:, None] + 0.5) *
                              self.bands[None, :36]))
        self.dct[:, 0] /= math.sqrt(2)
        self.timeline = torch.linspace(0, 1, 96, device=d)
        self.frame_ids = torch.arange(101, device=d)
        times = torch.arange(0, 96, 2, device=d)[:, None]
        self.patch_idx = (times + torch.tensor(
            [-6, -3, 0, 3, 6], device=d)).clamp(0, 95)
        self.local_idx = (times + torch.tensor(
            [-10, -5, 0, 5, 10], device=d)).clamp(0, 95)
        self.freq_idx = (torch.tensor([0, 6, 13, 20], device=d)[:, None] +
                         torch.arange(12, device=d))
        self.pool_weights = []
        for bins in (1, 3, 6):
            centers = torch.arange(bins, device=d) + 0.5
            position = (torch.arange(48, device=d) + 0.5) * (bins / 48)
            w = (1 - (centers[:, None] - position).abs()).clamp_min(0)
            self.pool_weights.append(w / w.sum(1, keepdim=True))

    def _spectra(self, X):
        x = torch.as_tensor(np.ascontiguousarray(X), device=self.device).float()
        x.mul_(1 / 32768)
        emphasized = torch.cat((x[:, :1], x[:, 1:] - 0.96 * x[:, :-1]), 1)
        spectrum = torch.stft(emphasized, 512, 160, 400, self.window,
                              pad_mode="constant", return_complex=True)
        mel = spectrum.abs().square().transpose(1, 2) @ self.mel.T
        mel = mel.clamp_min(1e-9).log()

        padding = x.new_zeros((len(x), 200))
        energy = torch.cat((padding, x, padding), 1).unfold(1, 400, 160)
        energy = energy.square().mean(-1)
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
        mass = (energy - threshold).clamp_min(0).sqrt().cumsum(1)
        lower = (mass < 0.012 * mass[:, -1:]).sum(1)
        upper = (mass < 0.988 * mass[:, -1:]).sum(1)
        first = torch.maximum(first, lower - 5)
        last = torch.where(valid, torch.minimum(last, upper + 5), last)
        span = (last - first + 10).clamp(36, 100).float()
        start = torch.minimum(((first + last - span) * 0.5).clamp_min(0),
                              100 - span)
        pos = start[:, None] + span[:, None] * self.timeline
        return self._time_sample(mel, pos), span

    @staticmethod
    def _time_sample(x, positions):
        pos = positions.clamp(0, x.size(1) - 1)
        lo = pos.long()
        row = torch.arange(len(x), device=x.device)[:, None]
        return torch.lerp(x[row, lo], x[row, (lo + 1).clamp_max(x.size(1) - 1)],
                          (pos - lo).unsqueeze(-1))

    def _descriptors(self, mel):
        cep = mel @ self.dct
        cep = cep - 0.82 * cep.mean(1, keepdim=True)
        velocity = _delta(cep)
        frames = torch.cat((cep, velocity, _delta(velocity)), -1)
        band = mel.reshape(len(mel), 96, 32, 2).mean(-1)
        band = band - 0.65 * band.mean(1, keepdim=True)
        band = band - band.mean(-1, keepdim=True)
        patches = band[:, self.patch_idx].flatten(2)
        local = band[:, self.local_idx][..., self.freq_idx]
        local = local.transpose(2, 3).flatten(3)
        local = local - local.mean(-1, keepdim=True)
        return frames, patches, local

    @staticmethod
    def _whitener(x, dim, ridge):
        mean = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(1e-4)
        z = (x - mean) / scale
        vals, vecs = torch.linalg.eigh(z.T @ z / len(z))
        proj = vecs[:, -dim:] / (vals[-dim:].clamp_min(0) + ridge).sqrt()
        matrix = (proj / scale[:, None]).contiguous()
        return matrix, mean @ matrix

    @staticmethod
    def _project(x, params):
        matrix, offset = params
        return x @ matrix - offset

    def _constants(self):
        self.prec = self.var.reciprocal()
        self.linear = (self.mu * self.prec).T.contiguous()
        self.quad = (-0.5 * self.prec.T).contiguous()
        self.offset = self.prior.log() - 0.5 * (
            self.mu.square() * self.prec + self.var.log()).sum(1)

    def _posterior(self, z):
        return (z @ self.linear + z.square() @ self.quad +
                self.offset).softmax(-1)

    def _dictionary(self, data, count, rng):
        count = min(count, len(data))
        centers = data[rng.choice(len(data), count, replace=False)].clone()
        for _ in range(22):
            sums = torch.zeros_like(centers)
            for block in data.split(8192):
                idx = (block @ centers.T).argmax(1)
                sums.index_add_(0, idx, block)
            centers = torch.where(sums.norm(dim=1, keepdim=True) > 0,
                                  _unit(sums), centers)
        return centers.T.contiguous()

    def _learn(self, X, rng):
        ids = rng.choice(len(X), min(5632, len(X)), replace=False)
        frames, patches, local = [], [], []
        for i in range(0, len(ids), 96):
            mel, _ = self._spectra(X[ids[i:i + 96]])
            f, p, l = self._descriptors(mel)
            frames.append(f[:, ::2].reshape(-1, f.size(-1)))
            patches.append(p.reshape(-1, p.size(-1)))
            local.append(l[:, ::4].reshape(-1, l.size(-1)))
        f, p, l = torch.cat(frames), torch.cat(patches), torch.cat(local)
        self.frame_params = self._whitener(f, 40, 0.04)
        self.patch_params = self._whitener(p, 72, 0.08)
        self.local_params = self._whitener(l, 36, 0.08)
        z = self._project(f, self.frame_params)
        k = min(64, len(z))
        self.mu = z[rng.choice(len(z), k, replace=False)].clone()
        self.var = torch.ones_like(self.mu)
        self.prior = z.new_full((k,), 1 / k)
        for _ in range(28):
            self._constants()
            resp = self._posterior(z)
            count = resp.sum(0).clamp_min(1e-4)
            self.mu = (resp.T @ z) / count[:, None]
            self.var = ((resp.T @ z.square()) / count[:, None] -
                        self.mu.square()).clamp_min(0.035)
            self.prior = count / count.sum()
        self._constants()
        self.first_scale = (self.prior[:, None] * self.var).rsqrt()
        self.second_scale = (2 * self.prior[:, None]).rsqrt()
        self.centers = self._dictionary(
            _unit(self._project(p, self.patch_params)), 896, rng)
        self.local_centers = self._dictionary(
            _unit(self._project(l, self.local_params)), 256, rng)

    @staticmethod
    def _code(x, centers, neighbors):
        similarity = x @ centers
        cutoff = similarity.topk(min(neighbors, centers.size(1)),
                                 sorted=False).values.amin(-1, keepdim=True)
        return (similarity - cutoff + 0.025).clamp_min(0)

    def _encode_view(self, mel, span):
        frames, patches, local = self._descriptors(mel)
        z = self._project(frames, self.frame_params)
        prob = self._posterior(z)
        fisher = []
        for bins in (1, 3, 6):
            a = z.reshape(-1, 96 // bins, z.size(-1))
            b = prob.reshape(-1, 96 // bins, prob.size(-1))
            n = b.sum(1).unsqueeze(-1)
            s = b.transpose(1, 2) @ a
            t = b.transpose(1, 2) @ a.square()
            first = (s - n * self.mu) * self.first_scale
            second = ((t - 2 * s * self.mu + n * self.mu.square()) *
                      self.prec - n) * self.second_scale
            v = _unit(_root(torch.cat((first, second), 2).flatten(1)))
            fisher.append(v.reshape(len(mel), -1) / math.sqrt(bins))

        code = self._code(_unit(self._project(patches, self.patch_params)),
                          self.centers, 22)
        local_code = self._code(_unit(self._project(local, self.local_params)),
                                self.local_centers, 10).flatten(2)
        dictionary, subbands = [], []
        for weights in self.pool_weights:
            bins = len(weights)
            maximum = code.reshape(len(code), bins, 48 // bins, -1).amax(2)
            v = torch.cat(((weights @ code).sqrt(), maximum.sqrt()), -1)
            dictionary.append(_unit(v).flatten(1) / math.sqrt(bins))
            subbands.append(_unit((weights @ local_code).sqrt()).flatten(1) /
                            math.sqrt(bins))

        coarse = mel.reshape(len(mel), 24, 4, 32, 2).mean((2, 4))
        coarse = coarse - 0.75 * coarse.mean(1, keepdim=True)
        coarse = coarse - coarse.mean((1, 2), keepdim=True)
        envelope = _unit(coarse.mean(2))
        shape = _unit((coarse - coarse.mean(2, keepdim=True)).flatten(1))
        raw = _unit(torch.cat((shape, 0.28 * envelope,
                               0.14 * (span[:, None] - 66) / 30), 1))
        return (_unit(torch.cat(fisher, 1)), _unit(torch.cat(dictionary, 1)),
                _unit(torch.cat(subbands, 1)), raw)

    def _encode(self, X, augment=False):
        mel, span = self._spectra(X)
        if augment:
            u = torch.rand((len(X), 8), generator=self.generator,
                           device=self.device) * 2 - 1
            time = self.timeline
            pos = (95 * time + u[:, :1] * 3 +
                   u[:, 1:2] * 8 * (time - 0.5) +
                   u[:, 2:3] * 6 * (math.pi * time).sin() +
                   u[:, 3:4] * 2 * (2 * math.pi * time).sin())
            mel = self._time_sample(mel, pos)
            level = mel.amax((1, 2), keepdim=True)
            floor = (level - 15 + 3 * u[:, 4:5, None] +
                     u[:, 5:6, None] * 2 * (self.bands / 32 - 1))
            mel = torch.logaddexp(mel, floor)
            mel = mel + u[:, 6:7, None] * (self.bands / 24 - 1)
            shift = 2.2 * u[:, 7:8]
        else:
            shift = mel.new_zeros((1, 1))
        views = []
        row = torch.arange(len(X), device=self.device)[:, None]
        transposed = mel.transpose(1, 2)
        for direction in (-0.85, 0.85):
            pos = (self.bands + (shift + direction) * self.warp_profile).clamp(0, 63)
            lo = pos.long()
            warped = torch.lerp(transposed[row, lo],
                                transposed[row, (lo + 1).clamp_max(63)],
                                (pos - lo).unsqueeze(-1)).transpose(1, 2)
            views.append(self._encode_view(warped, span))
        return tuple(_unit(a + b).half() for a, b in zip(*views))

    @staticmethod
    def _kernel(a, b):
        f, p, s, r = [(x @ y.T).float() for x, y in zip(a, b)]
        out = (0.41 * f + 0.32 * p + 0.16 * s + 0.11 * r - 1).mul_(3.8).exp_()
        out.add_((f - 1).mul_(1.7).exp_(), alpha=0.32)
        out.add_((p - 1).mul_(5).exp_(), alpha=0.27)
        out.add_((s - 1).mul_(5).exp_(), alpha=0.15)
        out.add_((r - 1).mul_(4).exp_(), alpha=0.10)
        return out

    def _solve_full(self, kernel, targets):
        n = len(kernel)
        ids = torch.linspace(0, n - 1, min(n, 1024),
                             device=self.device).round().long()
        cross = kernel[:, ids].float()
        core = cross[ids].clone()
        core.diagonal().add_(0.02)
        scale = 1.35
        factor = torch.linalg.cholesky(cross.T.double() @ cross.double() +
                                       scale * core.double())
        def precondition(residual):
            tmp = torch.cholesky_solve((cross.T @ residual).double(), factor)
            return residual - cross @ tmp.float()

        residual = targets.clone()
        direction = precondition(residual)
        rho = (residual * direction).sum(0)
        initial = residual.square().sum(0)
        solution = torch.zeros_like(residual)
        product = torch.empty_like(residual)
        for _ in range(175):
            for i in range(0, n, 512):
                product[i:i + 512] = kernel[i:i + 512].float() @ direction
            product.add_(direction, alpha=0.19)
            step = rho / (direction * product).sum(0).clamp_min(1e-25)
            solution.add_(direction * step)
            residual.sub_(product * step)
            if bool((residual.square().sum(0) <= initial * 2e-9).all()):
                break
            updated = precondition(residual)
            next_rho = (residual * updated).sum(0)
            direction.mul_(next_rho / rho.clamp_min(1e-25)).add_(updated)
            rho = next_rho
        return solution

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        self._setup()
        self._learn(X_train, rng)
        n = len(X_train)
        m = min(n, 16384)
        order = rng.permutation(n)
        self.bank = None
        for i in range(0, n, 96):
            v = self._encode(X_train[order[i:i + 96]])
            if self.bank is None:
                self.bank = tuple(t.new_empty((n, t.size(1))) for t in v)
            for dst, src in zip(self.bank, v):
                dst[i:i + len(src)].copy_(src)
        kernel = torch.empty((n, n), device=self.device, dtype=torch.float16)
        for i in range(0, n, 1024):
            left = tuple(t[i:i + 1024] for t in self.bank)
            for j in range(0, i + 1, 1024):
                right = tuple(t[j:j + 1024] for t in self.bank)
                block = self._kernel(left, right).half()
                kernel[i:i + 1024, j:j + 1024].copy_(block)
                if j != i:
                    kernel[j:j + 1024, i:i + 1024].copy_(block.T)

        labels = torch.as_tensor(y_train[order], device=self.device).long()
        targets = torch.zeros((n, 35), device=self.device)
        targets.scatter_(1, labels[:, None], 1)
        self.bias = targets.mean(0)
        targets.sub_(self.bias)
        self.coef = self._solve_full(kernel, targets)

        gram = kernel[:m, :m].double().mul_(0.42)
        gram.diagonal().add_(0.035)
        rhs = gram.new_zeros((m, 35))
        for i in range(0, n, 512):
            features = kernel[i:i + 512, :m].double()
            gram.addmm_(features.T, features)
            rhs.addmm_(features.T, targets[i:i + 512].double())
        del kernel
        torch.cuda.empty_cache()

        landmarks = tuple(t[:m] for t in self.bank)
        for _ in range(2):
            for i in range(0, n, 384):
                stop = min(i + 384, n)
                chunks = []
                for j in range(i, stop, 96):
                    query = self._encode(X_train[order[j:min(j + 96, stop)]],
                                         augment=True)
                    chunks.append(self._kernel(query, landmarks))
                features = torch.cat(chunks).double()
                gram.addmm_(features.T, features)
                rhs.addmm_(features.T, targets[i:stop].double())
        factor = torch.linalg.cholesky(gram)
        augmented = torch.cholesky_solve(rhs, factor).float()
        self.coef.mul_(0.64)
        self.coef[:m].add_(augmented, alpha=0.36)
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for i in range(len(X)):
            query = self._encode(X[i:i + 1])
            score = self._kernel(query, self.bank) @ self.coef + self.bias
            result[i] = score.argmax(1).item()
        return result
