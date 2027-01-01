import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x, bins):
        z = self.terrain(x)
        self.center = z.mean(0)
        self.scale = z.std(0, unbiased=False).clamp_min(1e-4)
        q = torch.linspace(0, 1, bins + 1, device=x.device)
        edges = torch.quantile(z, q, dim=0).T.contiguous()
        self.left = edges[:, :-1]
        self.width = (edges[:, 1:] - self.left).clamp_min(
            0.001 * self.scale[:, None]
        )

    @staticmethod
    def terrain(x):
        elev, aspect, slope, water, height, road, h9, h12, h15, fire = x[:, :10].T
        a = torch.deg2rad(aspect)
        s = torch.deg2rad(slope)
        extra = torch.stack(
            [
                a.sin(), a.cos(), s.sin() * a.sin(), s.sin() * a.cos(),
                elev - height, torch.hypot(water, height),
                torch.atan2(height, water + 1),
                road + fire, road - fire, road + water, fire + water,
                h9 - h15, h12 - 0.5 * (h9 + h15),
            ],
            dim=1,
        )
        return torch.cat((x[:, :10], extra), dim=1)

    def __call__(self, x):
        z = self.terrain(x)
        linear = ((z - self.center) / self.scale).clamp(-7, 7)
        pieces = ((z[:, :, None] - self.left) / self.width).clamp(0, 1)
        return torch.cat((linear, pieces.flatten(1) - 0.5, x[:, 10:] * 2), dim=1)


class _Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width * 2, width),
        )

    def forward(self, x):
        return x + self.layers(x)


class _Network(nn.Module):
    def __init__(self, inputs, width, dropout, neighbors):
        super().__init__()
        self.neighbors = neighbors
        self.body = nn.Sequential(
            nn.Linear(inputs, width), _Block(width, dropout),
            _Block(width, dropout), nn.LayerNorm(width),
        )
        self.key = nn.Linear(width, 48)
        self.base = nn.Linear(width, 7)
        self.label = nn.Embedding(7, 48)
        self.delta = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 48))
        self.readout = nn.Sequential(
            nn.Linear(width + 48, width), nn.LayerNorm(width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width, 7),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(18.0)))
        self.vote = nn.Parameter(torch.tensor(0.5))

    def encode(self, x):
        h = self.body(x)
        return h, F.normalize(self.key(h), dim=-1)

    def classify(self, h, key, near, labels):
        diff = key[:, None, :] - near
        score = -diff.square().sum(-1) * self.log_temp.exp().clamp(3, 80)
        weight = score.softmax(1)
        context = self.label(labels) + self.delta(diff * 5)
        pooled = (weight[:, :, None] * context).sum(1)
        votes = (F.one_hot(labels, 7).to(weight.dtype) * weight[:, :, None]).sum(1)
        return (
            self.base(h) + self.readout(torch.cat((h, pooled), dim=1))
            + self.vote * torch.log(votes + 0.025)
        )


class Classifier:
    @staticmethod
    def _array(x):
        return np.ascontiguousarray(x, dtype=np.float32)

    @staticmethod
    def _bank(net, x):
        return torch.cat([net.encode(chunk)[1] for chunk in x.split(1024)])

    @staticmethod
    def _output(net, x, bank, labels):
        h, key = net.encode(x)
        nearest = (key @ bank.T).topk(net.neighbors, dim=1).indices
        return net.classify(h, key, bank[nearest], labels[nearest])

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_float32_matmul_precision("highest")
        raw = torch.as_tensor(self._array(X_train), device=self.device)
        y = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device).long()
        self.members = []
        rng = np.random.default_rng(seed)
        folds = [[] for _ in range(12)]
        for c in np.unique(y_train):
            rows = rng.permutation(np.flatnonzero(y_train == c))
            for fold, part in zip(folds, np.array_split(rows, len(folds))):
                fold.extend(part.tolist())

        configs = [
            (16, 160, 0.12, 24), (24, 192, 0.16, 32),
            (12, 192, 0.10, 16), (20, 160, 0.18, 40),
            (32, 160, 0.12, 24), (16, 224, 0.16, 32),
        ]
        for m, (bins, width, dropout, k) in enumerate(configs):
            now = time.monotonic()
            remaining = start + 4100 - now
            if remaining < 50 and self.members:
                break
            end = now + remaining / (len(configs) - m)
            train_mask = torch.ones(len(y), dtype=torch.bool, device=self.device)
            valid = torch.tensor(folds[m], device=self.device, dtype=torch.long)
            train_mask[valid] = False
            feat = _Features(raw[train_mask], bins)
            x = feat(raw)
            xt, yt = x[train_mask], y[train_mask]
            xv, yv = x[valid], y[valid]
            net = _Network(x.shape[1], width, dropout, k).to(self.device)
            opt = torch.optim.AdamW(
                net.parameters(), lr=0.0016, weight_decay=0.012,
                fused=self.device.type == "cuda",
            )
            best = float("inf")
            best_state = None
            stale = 0
            lr = 0.0016
            for epoch in range(145):
                net.eval()
                with torch.no_grad():
                    bank = self._bank(net, xt)
                net.train()
                for idx in torch.randperm(len(yt), device=self.device).split(192):
                    h, key = net.encode(xt[idx])
                    with torch.no_grad():
                        # Mine against a common snapshot so that both sides use
                        # the same coordinates throughout this epoch.
                        similarity = bank[idx] @ bank.T
                        similarity.scatter_(1, idx[:, None], -2.0)
                        pool = similarity.topk(k + 8, dim=1).indices
                        take = torch.rand(pool.shape, device=self.device).topk(k, dim=1).indices
                        ids = pool.gather(1, take)
                        unique, inverse = ids.flatten().unique(return_inverse=True)
                    near = net.encode(xt[unique])[1][inverse].reshape(len(idx), k, -1)
                    logits = net.classify(h, key, near, yt[ids])
                    loss = F.cross_entropy(logits, yt[idx], label_smoothing=0.025)
                    loss = loss + 0.15 * F.cross_entropy(net.base(h), yt[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                    opt.step()
                    if time.monotonic() >= end:
                        break
                net.eval()
                with torch.no_grad():
                    bank = self._bank(net, xt)
                    logits = torch.cat([
                        self._output(net, chunk, bank, yt) for chunk in xv.split(256)
                    ])
                    metric = F.cross_entropy(logits, yv).item()
                if metric < best - 0.0005:
                    best = metric
                    best_state = {n: p.detach().clone() for n, p in net.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                if stale >= 12:
                    if lr < 0.0003:
                        break
                    lr *= 0.4
                    for group in opt.param_groups:
                        group["lr"] = lr
                    net.load_state_dict(best_state)
                    stale = 0
                if time.monotonic() >= end:
                    break
            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                bank = self._bank(net, x)
            self.members.append((feat, net, bank, y))
        return self

    @torch.inference_mode()
    def predict(self, X):
        if not len(X):
            return np.empty(0, dtype=np.int64)
        raw = torch.as_tensor(self._array(X), device=self.device)
        result = []
        for chunk in raw.split(32):
            n = len(chunk)
            if n < 32:
                chunk = torch.cat((chunk, chunk[-1:].expand(32 - n, -1)))
            scores = None
            for feat, net, bank, labels in self.members:
                logits = self._output(net, feat(chunk), bank, labels)
                prob = logits.softmax(1)
                scores = prob if scores is None else scores + prob
            result.append(scores[:n].argmax(1))
        return torch.cat(result).cpu().numpy()
