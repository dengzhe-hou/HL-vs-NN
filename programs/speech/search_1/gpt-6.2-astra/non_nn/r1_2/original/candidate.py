import math
import numpy as np
import torch


def _normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda")

    def _setup(self, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        d = self.device
        self.window = torch.hann_window(400, device=d)
        edges = 700 * torch.expm1(
            torch.linspace(math.log1p(35 / 700), math.log1p(7850 / 700), 66, device=d)
        )
        hz = torch.arange(257, device=d) * 31.25
        slopes = (hz[:, None] - edges[:-1]) / edges.diff()
        self.filters = torch.minimum(slopes[:, :-1], 1 - slopes[:, 1:]).clamp_min(0)
        i = torch.arange(64, device=d)
        self.dct = (
            torch.cos(math.pi / 64 * (i[:, None] + 0.5) * i[None, :32])
            * math.sqrt(2 / 64)
        )
        self.dct[:, 0] /= math.sqrt(2)
        self.frame_index = torch.arange(100, device=d)
        self.band_index = torch.arange(64, device=d)
        self.pool_centers = torch.linspace(0, 1, 5, device=d)

    def _uniform(self, n, low, high):
        return torch.rand(n, device=self.device, generator=self.generator) * (high - low) + low

    def _spectral(self, samples, augment):
        a = torch.as_tensor(samples, device=self.device).float() / 32768
        a = a - a.mean(1, keepdim=True)
        x = torch.cat((a[:, :1] * 0.03, a[:, 1:] - 0.97 * a[:, :-1]), dim=1)
        spec = torch.stft(
            x, 512, 160, 400, self.window, return_complex=True, pad_mode="constant"
        )
        power = spec[:, :, :100].abs().square().transpose(1, 2) @ self.filters
        if augment:
            n = len(a)
            idx = self.band_index.float()[None, :]
            stretch = self._uniform(n, -0.105, 0.105)[:, None]
            coord = (idx + stretch * 45 * (1 - torch.exp(-idx / 22))).clamp(0, 63)
            left = coord.long()
            def fetch(k):
                return power.gather(2, k[:, None].expand(-1, 100, -1))
            power = torch.lerp(fetch(left), fetch((left + 1).clamp_max(63)), (coord - left)[:, None])
        energy = power.sum(2)
        peak = energy.amax(1, keepdim=True).clamp_min(1e-10)
        floor = energy.kthvalue(12, dim=1, keepdim=True).values
        activity = ((energy - 1.15 * floor).clamp_min(0) / peak).sqrt()
        mass = activity + 0.035 * activity.amax(1, keepdim=True) + 1e-6
        phase = (mass.cumsum(1) - 0.5 * mass) / mass.sum(1, keepdim=True)
        clock = (self.frame_index + 0.5) / 100
        phase = 0.83 * phase + 0.17 * clock
        if augment:
            phase = (
                (phase - 0.5) * self._uniform(len(a), 0.88, 1.14)[:, None]
                + 0.5 + self._uniform(len(a), -0.055, 0.055)[:, None]
            ).clamp(0, 1)
        band_floor = power.kthvalue(12, dim=1, keepdim=True).values
        power = torch.maximum(power - 0.8 * band_floor, power * 0.18)
        logmel = (power / peak[:, :, None] + 1e-6).log()
        logmel = logmel - 0.55 * logmel.mean(1, keepdim=True)
        return logmel, phase, activity

    def _patch(self, mel, view):
        if view == 0:
            c = mel @ self.dct
            t = self.frame_index
            def average(offset):
                return (
                    c[:, (t + offset - 1).clamp(0, 99)]
                    + c[:, (t + offset).clamp(0, 99)]
                    + c[:, (t + offset + 1).clamp(0, 99)]
                ) / 3
            return torch.cat((c, average(-3), average(3), average(-8), average(8)), 2)
        b = mel.reshape(len(mel), 100, 32, 2).mean(-1)
        t = self.frame_index
        return torch.cat([b[:, (t + k).clamp(0, 99)] for k in (-4, -2, 0, 2, 4)], 2)

    def _responsibility(self, z, model):
        linear, quadratic, offset = model["density"]
        return (z @ linear + z.square() @ quadratic + offset).softmax(-1)

    def _refresh(self, model, mu, var, pi):
        prec = var.reciprocal()
        model["density"] = (
            (mu * prec).T.contiguous(),
            (-0.5 * prec).T.contiguous(),
            pi.log() - 0.5 * (mu.square() * prec + var.log()).sum(1),
        )
        model["mu"] = mu
        model["var"] = var
        model["pi"] = pi

    def _fit_dictionary(self, samples, view):
        chunks = []
        ids = self.rng.choice(len(samples), min(6000, len(samples)), replace=False)
        for j in range(0, len(ids), 96):
            mel, _, activity = self._spectral(samples[ids[j:j + 96]], False)
            p = self._patch(mel, view)
            index = torch.multinomial(
                activity + 0.13, 46, replacement=False, generator=self.generator
            )
            chunks.append(p.gather(1, index[:, :, None].expand(-1, -1, p.size(2))).flatten(0, 1))
        p = torch.cat(chunks)
        del chunks
        mean = p.mean(0)
        p.sub_(mean)
        std = p.std(0).clamp_min(0.025)
        p.div_(std)
        v, u = torch.linalg.eigh(p.T @ p / len(p))
        dim = 40 if view == 0 else 36
        proj = u[:, -dim:] * v[-dim:].clamp_min(0.005).rsqrt()
        z = (p @ proj).clamp(-8, 8)
        del p
        model = {"mean": mean, "proj": proj / std[:, None]}
        k = min(64, len(z))
        mu = z[self.rng.choice(len(z), k, replace=False)].clone()
        for _ in range(7):
            sums = torch.zeros_like(mu)
            counts = z.new_zeros(k)
            for part in z.split(16384):
                h = (part @ mu.T - 0.5 * mu.square().sum(1)).argmax(1)
                w = torch.zeros((len(part), k), device=self.device)
                w.scatter_(1, h[:, None], 1)
                sums.addmm_(w.T, part)
                counts += w.sum(0)
            mu = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), mu)
        self._refresh(model, mu, torch.ones_like(mu), z.new_full((k,), 1 / k))
        for _ in range(22):
            sums = torch.zeros_like(mu)
            squares = torch.zeros_like(mu)
            counts = z.new_zeros(k)
            for part in z.split(16384):
                w = self._responsibility(part, model)
                counts += w.sum(0)
                sums.addmm_(w.T, part)
                squares.addmm_(w.T, part.square())
            counts.clamp_min_(0.001)
            mu = sums / counts[:, None]
            var = (squares / counts[:, None] - mu.square()).clamp_min(0.035)
            self._refresh(model, mu, var, counts / counts.sum())
        return model

    def _features(self, samples, augment=False):
        mel, phase, activity = self._spectral(samples, augment)
        weight = 0.22 + activity.sqrt()
        local = (1 - 4 * (phase[:, :, None] - self.pool_centers).abs()).clamp_min(0)
        pools = torch.cat((torch.ones_like(phase[:, :, None]), local), 2) * weight[:, :, None]
        result = []
        for view, model in enumerate(self.models):
            z = ((self._patch(mel, view) - model["mean"]) @ model["proj"]).clamp(-8, 8)
            prob = self._responsibility(z, model)
            mu, var, pi = model["mu"], model["var"], model["pi"]
            stats = torch.cat((z, z.square()), 2)
            blocks = []
            for j in range(pools.size(2)):
                w = prob * pools[:, :, j:j + 1]
                n = w.sum(1)[:, :, None]
                s, t = (w.transpose(1, 2) @ stats).chunk(2, dim=-1)
                first = (s - n * mu) * var.rsqrt()
                second = ((t - 2 * s * mu + n * mu.square()) / var - n) * 0.70710678
                fv = torch.cat((first, second), 2) * pi.rsqrt()[:, None]
                fv = fv.flatten(1)
                blocks.append(_normalize(fv.sign() * fv.abs().sqrt()))
            result.append(_normalize(torch.cat(blocks, 1)).half())
        centers = torch.linspace(0, 1, 24, device=self.device)
        w = torch.exp(-0.5 * ((phase[:, :, None] - centers) / 0.035).square())
        w *= weight[:, :, None]
        pooled = w.transpose(1, 2) @ mel / w.sum(1)[:, :, None].clamp_min(1e-7)
        pooled -= pooled.mean(dim=(1, 2), keepdim=True)
        result.append(_normalize(pooled.flatten(1)).half())
        return result

    def _kernel(self, feats):
        sims = [(x @ ref.T).float() for x, ref in zip(feats, self.references)]
        a, b, c = sims
        combined = 0.42 * a + 0.38 * b + 0.20 * c
        return (
            (2.8 * (combined - 1)).exp()
            + 0.18 * (4.0 * (a - 1)).exp()
            + 0.18 * (4.0 * (b - 1)).exp()
            + 0.10 * (5.0 * (c - 1)).exp()
        )

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        self._setup(seed)
        self.models = [self._fit_dictionary(X_train, v) for v in range(2)]
        n = len(y_train)
        m = min(16384, n)
        ids = self.rng.choice(n, m, replace=False)
        self.references = []
        for start in range(0, m, 96):
            f = self._features(X_train[ids[start:start + 96]])
            if not self.references:
                self.references = [x.new_empty((m, x.size(1))) for x in f]
            for ref, x in zip(self.references, f):
                ref[start:start + len(x)] = x
        labels = torch.as_tensor(np.asarray(y_train), device=self.device).long()
        target = torch.eye(35, device=self.device)[labels]
        gram = torch.empty((m, m), device=self.device, dtype=torch.float64)
        rhs = gram.new_zeros((m, 35))
        for start in range(0, m, 128):
            kernel = self._kernel([ref[start:start + 128] for ref in self.references])
            gram[start:start + len(kernel)] = 0.08 * kernel
        gram.diagonal().add_(0.008)
        for epoch in range(3):
            order = self.rng.permutation(n)
            for start in range(0, n, 768):
                idx = order[start:start + 768]
                kernels = []
                for j in range(0, len(idx), 96):
                    f = self._features(X_train[idx[j:j + 96]], augment=epoch > 0)
                    kernels.append(self._kernel(f))
                k = torch.cat(kernels).double()
                gram.addmm_(k.T, k)
                rhs.addmm_(k.T, target[idx].double())
        self.coef = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram)).float()
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 16):
            samples = np.asarray(X[start:start + 16])
            count = len(samples)
            if count < 16:
                padded = np.zeros((16, 16000), dtype=np.int16)
                padded[:count] = samples
                samples = padded
            scores = self._kernel(self._features(samples)) @ self.coef
            output[start:start + count] = scores[:count].argmax(1).cpu().numpy()
        return output
