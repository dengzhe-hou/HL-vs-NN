import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features(nn.Module):
    def __init__(self, raw):
        super().__init__()
        numeric = self.numeric(raw)
        self.register_buffer("center", numeric.mean(0))
        self.register_buffer("scale", numeric.std(0, unbiased=False).clamp_min(0.01))
        levels = torch.linspace(0, 1, 33, device=raw.device)
        knots = torch.quantile(numeric, levels, dim=0).T.contiguous()
        self.register_buffer("left", knots[:, :-1].contiguous())
        self.register_buffer("width", (knots[:, 1:] - knots[:, :-1]).clamp_min(0.001))
        self.n_numeric = numeric.shape[1]

    @staticmethod
    def numeric(raw):
        v = raw[:, :10]
        aspect = v[:, 1] * (math.pi / 180)
        slope = v[:, 2] * (math.pi / 180)
        north = aspect.cos()
        east = aspect.sin()
        water = torch.hypot(v[:, 3], v[:, 4])
        return torch.cat((
            v,
            torch.stack((
                north, east, north * slope.sin(), east * slope.sin(),
                v[:, 0] - v[:, 4], water,
                torch.atan2(v[:, 4], v[:, 3].clamp_min(1)),
                v[:, 6] - v[:, 8], v[:, 7] - 0.5 * (v[:, 6] + v[:, 8]),
                v[:, 5] - v[:, 9], v[:, 5] + v[:, 9],
            ), 1),
        ), 1)

    def forward(self, raw):
        v = self.numeric(raw)
        linear = ((v - self.center) / self.scale).clamp(-8, 8)
        pieces = ((v.unsqueeze(-1) - self.left) / self.width).clamp(0, 1)
        return torch.cat((linear, pieces.flatten(1), raw[:, 10:]), dim=1)


class _Net(nn.Module):
    def __init__(self, n_num, dropout):
        super().__init__()
        self.n_num = n_num
        self.embedding = nn.Parameter(torch.empty(n_num, 32, 12))
        nn.init.normal_(self.embedding, std=0.10)
        self.input = nn.Linear(n_num * 13 + 44, 224)
        self.block = nn.Sequential(
            nn.LayerNorm(224), nn.Linear(224, 320), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(320, 224),
        )
        self.norm = nn.LayerNorm(224)
        self.key = nn.Linear(224, 48)
        self.base = nn.Sequential(nn.Linear(224, 160), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(160, 7))
        self.log_scale = nn.Parameter(torch.tensor(2.8))
        self.vote_weight = nn.Parameter(torch.tensor(0.9))
        self.correction = nn.Sequential(nn.Linear(224 + 7, 96), nn.SiLU(),
                                        nn.Linear(96, 7))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def encode(self, x):
        d = self.n_num
        pieces = x[:, d:-44].reshape(-1, d, 32)
        emb = torch.einsum("bns,nse->bne", pieces - 0.5, self.embedding)
        h = self.input(torch.cat((x[:, :d], emb.flatten(1), x[:, -44:]), 1))
        h = self.norm(h + self.block(h))
        key = F.normalize(self.key(h), dim=1)
        return h, key

    def classify(self, h, sims, labels):
        weights = (sims * self.log_scale.exp().clamp(max=150)).softmax(1)
        vote = (weights.unsqueeze(2) * labels).sum(1)
        base = self.base(h)
        logits = (base + self.vote_weight * (vote + 0.015).log()
                  + self.correction(torch.cat((h, vote), 1)))
        return logits, base


class Classifier:
    @staticmethod
    @torch.no_grad()
    def _bank(net, x):
        net.eval()
        return torch.cat([net.encode(batch)[1] for batch in x.split(512)])

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
        raw = torch.as_tensor(np.ascontiguousarray(X_train), dtype=torch.float32,
                              device=self.device)
        y = torch.as_tensor(np.ascontiguousarray(y_train), dtype=torch.long,
                            device=self.device)
        self.labels = F.one_hot(y, 7).float()
        self.features = _Features(raw)
        x = self.features(raw)
        self.members = []
        n = len(y)
        for member in range(6):
            if member and time.monotonic() - start > 3800:
                break
            torch.manual_seed(int(seed) + 701 * member)
            net = _Net(self.features.n_numeric, (0.12, 0.16, 0.09)[member % 3])
            net.to(self.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.0014,
                                    weight_decay=0.025,
                                    fused=self.device.type == "cuda")
            epochs = (110, 135, 155)[member % 3]
            count = min((32, 48, 24)[member % 3], max(1, n - 1))
            for epoch in range(epochs):
                bank = self._bank(net, x)
                net.train()
                progress = epoch / max(epochs - 1, 1)
                lr = 0.0014 * min(1.0, (epoch + 1) / 4) * (
                    0.10 + 0.90 * (1 + math.cos(math.pi * progress)) / 2)
                for group in opt.param_groups:
                    group["lr"] = lr
                # Each epoch supplies a fixed leave-one-out neighborhood graph.
                with torch.no_grad():
                    graph = []
                    for first in range(0, n, 512):
                        queries = bank[first:first + 512]
                        sims = queries @ bank.T
                        rows = torch.arange(len(queries), device=self.device)
                        sims[rows, first + rows] = -2
                        graph.append(sims.topk(count, dim=1).indices)
                    graph = torch.cat(graph)
                for idx in torch.randperm(n, device=self.device).split(192):
                    h, key = net.encode(x[idx])
                    near = graph[idx]
                    sims = (bank[near] * key.unsqueeze(1)).sum(-1)
                    logits, base = net.classify(h, sims, self.labels[near])
                    loss = F.cross_entropy(logits, y[idx], label_smoothing=0.025)
                    loss = loss + 0.23 * F.cross_entropy(
                        base, y[idx], label_smoothing=0.035)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5)
                    opt.step()
                if time.monotonic() - start > 4120:
                    break
            bank = self._bank(net, x)
            self.members.append((net, bank, count))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        # A fixed query shape keeps inference kernels identical for single rows
        # and for the final partial block of any larger request.
        size = 32
        for first in range(0, len(X), size):
            raw = torch.as_tensor(np.ascontiguousarray(X[first:first + size]),
                                  dtype=torch.float32, device=self.device)
            valid = len(raw)
            if valid < size:
                raw = torch.cat((raw, raw[-1:].expand(size - valid, -1)))
            x = self.features(raw)
            total = torch.zeros(size, 7, device=self.device)
            for net, bank, count in self.members:
                h, key = net.encode(x)
                sims, near = (key @ bank.T).topk(count, dim=1)
                logits, _ = net.classify(h, sims, self.labels[near])
                total.add_(logits.softmax(1))
            result[first:first + valid] = total[:valid].argmax(1).cpu().numpy()
        return result
