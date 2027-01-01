import math
import numpy as np
import torch


class Classifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.storage = torch.float16 if self.device.type == "cuda" else torch.float32

    def _images(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(np.ascontiguousarray(x))
        return x.to(self.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

    @staticmethod
    def _unit(x):
        return x * x.square().sum(-1, keepdim=True).clamp_min(1e-12).rsqrt()

    def _local(self, x, model):
        size = model["size"]
        if model["kind"] == "fisher":
            left = torch.cat((x[:, :, :, :1], x[:, :, :, :-1]), dim=3)
            right = torch.cat((x[:, :, :, 1:], x[:, :, :, -1:]), dim=3)
            top = torch.cat((x[:, :, :1], x[:, :, :-1]), dim=2)
            bottom = torch.cat((x[:, :, 1:], x[:, :, -1:]), dim=2)
            dx = right - left
            dy = bottom - top
            channel = (dx.square() + dy.square()).argmax(1, keepdim=True)
            dx = dx.gather(1, channel)
            dy = dy.gather(1, channel)
            magnitude = (dx.square() + dy.square()).sqrt()
            angle = torch.atan2(dy, dx) * (8.0 / math.pi)
            base = angle.floor()
            part = angle - base
            index = base.long() % 8
            hist = torch.zeros((len(x), 8, 32, 32), device=self.device)
            hist.scatter_add_(1, index, magnitude * (1 - part))
            hist.scatter_add_(1, (index + 1) % 8, magnitude * part)
            cells = torch.cat((hist, x), dim=1).reshape(len(x), 11, 16, 2, 16, 2).mean((3, 5))
            blocks = cells.unfold(2, size, 1).unfold(3, size, 1)
            h = blocks[:, :8].permute(0, 2, 3, 1, 4, 5).flatten(3)
            h = self._unit(h.clamp_min(0).sqrt())
            color = blocks[:, 8:].permute(0, 2, 3, 1, 4, 5).flatten(3)
            return torch.cat((h, color * 0.45), -1).flatten(1, 2)
        blocks = x.unfold(2, size, 2).unfold(3, size, 2)
        p = blocks.permute(0, 2, 3, 1, 4, 5).flatten(3).flatten(1, 2)
        p = p - p.mean(-1, keepdim=True)
        return p * (p.square().mean(-1, keepdim=True) + 0.008).rsqrt()

    def _pool(self, side, grid):
        axis = (torch.arange(side, device=self.device) + 0.5) / side
        centers = (torch.arange(grid, device=self.device) + 0.5) / grid
        a = torch.exp(-0.5 * ((axis[None] - centers[:, None]) * grid / 0.55).square())
        windows = (a[:, None, :, None] * a[None, :, None, :]).reshape(grid * grid, -1)
        windows = torch.cat((torch.ones_like(windows[:1]), windows))
        return windows / windows.sum(1, keepdim=True)

    def _fit_local(self, X, model, rng):
        ids = rng.choice(len(X), min(6000, len(X)), replace=False)
        samples = []
        for start in range(0, len(ids), 64):
            local = self._local(self._images(X[ids[start:start + 64]]), model)
            positions = torch.randint(local.shape[1], (len(local), 28), generator=self.gen,
                                      device=self.device)
            samples.append(local[torch.arange(len(local), device=self.device)[:, None], positions])
        samples = torch.cat(samples).flatten(0, 1)
        model["mean"] = samples.mean(0)
        samples -= model["mean"]
        vals, vec = torch.linalg.eigh(samples.T @ samples / len(samples))
        dims = model["dims"]
        vals = vals[-dims:].clamp_min(0)
        reg = 0.065 if model["kind"] == "patch" else 0.00025
        model["proj"] = (vec[:, -dims:] * (vals + reg).rsqrt()).contiguous()
        data = samples @ model["proj"]
        del samples
        patch = model["kind"] == "patch"
        if patch:
            data = self._unit(data)
        k = min(model["k"], len(data))
        order = torch.randperm(len(data), generator=self.gen, device=self.device)
        centers = data[order[:k]].clone()
        for _ in range(15):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(k, device=self.device)
            bias = 0 if patch else -0.5 * centers.square().sum(1)
            for batch in data.split(8192):
                label = (batch @ centers.T + bias).argmax(1)
                sums.index_add_(0, label, batch)
                counts += torch.bincount(label, minlength=k)
            replacements = torch.randint(len(data), (k,), device=self.device, generator=self.gen)
            centers = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1),
                                  data[replacements])
            if patch:
                centers = self._unit(centers)
        if patch:
            model["dictionary"] = centers.T.contiguous()
        else:
            var = torch.ones_like(centers)
            prior = torch.full((k,), 1.0 / k, device=self.device)
            for _ in range(12):
                inv = var.reciprocal()
                linear = (centers * inv).T.contiguous()
                quad = (-0.5 * inv).T.contiguous()
                bias = prior.log() - 0.5 * (centers.square() * inv + var.log()).sum(1)
                sums = torch.zeros_like(centers)
                squares = torch.zeros_like(centers)
                counts = torch.zeros_like(prior)
                for batch in data.split(8192):
                    square = batch.square()
                    q = (batch @ linear + square @ quad + bias).softmax(1)
                    sums += q.T @ batch
                    squares += q.T @ square
                    counts += q.sum(0)
                centers = sums / counts[:, None].clamp_min(1e-6)
                var = (squares / counts[:, None].clamp_min(1e-6) - centers.square()).clamp_min(0.045)
                prior = counts.clamp_min(1) / counts.clamp_min(1).sum()
            inv = var.reciprocal()
            model.update(mu=centers, inv=inv, sd=inv.sqrt(), prior=prior,
                         linear=(centers * inv).T.contiguous(), quad=(-0.5 * inv).T.contiguous(),
                         bias=prior.log() - 0.5 * (centers.square() * inv + var.log()).sum(1))
        model["pool"] = self._pool(math.isqrt(local.shape[1]), 3 if patch else 2)

    def _encode(self, x, m):
        v = (self._local(x, m) - m["mean"]) @ m["proj"]
        pool = m["pool"]
        if m["kind"] == "patch":
            v = self._unit(v) @ m["dictionary"]
            v = (v - 0.18).clamp_min_(0)
            f = (pool @ v).clamp_min_(0).sqrt_()
        else:
            square = v.square()
            q = (v @ m["linear"] + square @ m["quad"] + m["bias"]).softmax(-1)
            weighted = (pool[None, :, :, None] * q[:, None]).transpose(2, 3)
            mass = weighted.sum(-1, keepdim=True)
            first = weighted @ v[:, None]
            second = weighted @ square[:, None]
            residual = first - mass * m["mu"]
            second = (second - m["mu"] * (first + residual)) * m["inv"] - mass
            f = torch.cat((residual * m["sd"], second * (0.5 ** 0.5)), -1)
            f = (f * m["prior"].rsqrt()[:, None]).flatten(2)
            f = f.sign() * f.abs().sqrt()
        return self._unit(self._unit(f).flatten(1))

    @staticmethod
    def _kernel(dot, bandwidth):
        return (dot.float().clamp(-1, 1) - 1).mul_(bandwidth).exp_()

    @torch.inference_mode()
    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        rng = np.random.default_rng(int(seed))
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.classes, labels = np.unique(np.asarray(y_train).reshape(-1), return_inverse=True)
        n = len(labels)
        self.models = [
            dict(kind="patch", size=6, dims=96, k=1024),
            dict(kind="patch", size=10, dims=160, k=1024),
            dict(kind="fisher", size=4, dims=36, k=64)
        ]
        gram = torch.zeros((n, n), device=self.device)
        for m in self.models:
            self._fit_local(X_train, m, rng)
            banks = None
            for start in range(0, n, 48):
                x = self._images(X_train[start:start + 48])
                for j, view in enumerate((x, x.flip((3,)))):
                    f = self._encode(view, m)
                    if banks is None:
                        banks = [torch.empty((n, f.shape[1]), device=self.device, dtype=self.storage)
                                 for _ in range(2)]
                    banks[j][start:start + len(x)] = f
            subset = torch.as_tensor(rng.choice(n, min(768, n), replace=False), device=self.device)
            sample = banks[0][subset].float()
            distance = (1 - (sample @ sample.T).mean()).clamp_min(0.02).item()
            m["bandwidth"] = 1.5 / distance
            m["banks"] = banks
            scale = 0.25 / len(self.models)
            for start in range(0, n, 512):
                end = min(start + 512, n)
                block = gram[start:end, :end]
                for a in banks:
                    for b in banks:
                        block.add_(self._kernel(a[start:end] @ b[:end].T, m["bandwidth"]), alpha=scale)
        gram.diagonal().add_(0.055)
        target = torch.zeros((n, len(self.classes)), device=self.device)
        target.scatter_(1, torch.as_tensor(labels, device=self.device)[:, None], 1)
        factor = torch.linalg.cholesky(gram)
        del gram
        self.coef = torch.cholesky_solve(target, factor).contiguous()
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return self.classes[:0].copy()
        result = []
        for start in range(0, len(X), 32):
            x = self._images(X[start:start + 32])
            views = torch.cat((x, x.flip((3,))))
            scores = torch.zeros((len(views), len(self.classes)), device=self.device)
            for m in self.models:
                f = self._encode(views, m).to(self.storage)
                for bank in m["banks"]:
                    scores += self._kernel(f @ bank.T, m["bandwidth"]) @ self.coef
            result.append((scores[:len(x)] + scores[len(x):]).argmax(1).cpu().numpy())
        return self.classes[np.concatenate(result)]
