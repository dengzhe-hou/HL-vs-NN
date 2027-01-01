import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _numeric(x):
    elev, aspect, slope, water, vertical, road, morning, noon, evening, fire = x[:, :10].unbind(1)
    az = torch.deg2rad(aspect)
    tilt = torch.deg2rad(slope)
    east = az.sin()
    north = az.cos()
    return torch.stack((
        elev, aspect, slope, water, vertical, road, morning, noon, evening, fire,
        east, north, east * tilt.sin(), north * tilt.sin(),
        elev - vertical, torch.hypot(water, vertical),
        torch.atan2(vertical, water + 10.0),
        torch.log1p(water.clamp_min(0)), torch.log1p(road.clamp_min(0)),
        torch.log1p(fire.clamp_min(0)), road - fire,
        torch.minimum(road, fire), morning - evening,
    ), dim=1)


class _Network(nn.Module):
    def __init__(self, knots, width, memory):
        super().__init__()
        self.memory = memory
        self.register_buffer("left", knots[:, :-1].contiguous())
        self.register_buffer("span", (knots[:, 1:] - knots[:, :-1]).clamp_min(0.025))
        n, bins = self.left.shape
        self.input = nn.Linear(n * (bins + 1) + 44, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                          nn.SiLU(), nn.Dropout(0.12), nn.Linear(width * 2, width))
            for _ in range(2)
        ])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.SiLU(),
                                  nn.Dropout(0.12), nn.Linear(width, 7))
        if memory:
            self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 40))
            self.value = nn.Embedding(7, width)
            self.delta = nn.Linear(40, width, bias=False)
            self.scale = nn.Parameter(torch.tensor(2.6))
            self.vote = nn.Parameter(torch.tensor(1.0))

    def encode(self, x):
        z = x[:, :self.left.shape[0]]
        pieces = ((z.unsqueeze(-1) - self.left) / self.span).clamp(0, 1)
        h = self.input(torch.cat((x, pieces.flatten(1)), 1))
        h = h + self.blocks[0](h)
        return h

    def keys(self, h):
        return F.normalize(self.key(h), dim=1, eps=1e-6)

    def classify(self, h, q=None, keys=None, labels=None):
        if self.memory:
            scores, ids = (q @ keys.T).topk(min(48, len(keys)), dim=1)
            weights = (scores * self.scale.exp().clamp(max=100)).softmax(1)
            neighbor_labels = labels[ids]
            w = weights.unsqueeze(1)
            context = torch.bmm(w, self.value(neighbor_labels)).squeeze(1)
            offset = q - torch.bmm(w, keys[ids]).squeeze(1)
            h = h + context + self.delta(offset)
            votes = torch.bmm(w, F.one_hot(neighbor_labels, 7).to(q.dtype)).squeeze(1)
        h = h + self.blocks[1](h)
        logits = self.head(h)
        if self.memory:
            logits = logits + self.vote * (votes + 0.035).log()
        return logits


class Classifier:
    def _features(self, a):
        z = ((_numeric(a) - self.center) / self.scale).clamp(-8, 8)
        return torch.cat((z, a[:, 10:54]), dim=1)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
        a = torch.as_tensor(X_train, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(y_train, dtype=torch.long, device=self.device)
        raw = _numeric(a)
        self.center = raw.mean(0)
        self.scale = raw.std(0, unbiased=False).clamp_min(1e-4)
        x = self._features(a)
        self.models = []
        self.labels = y
        n = len(y)
        positions = torch.arange(n, device=self.device)
        for member in range(8):
            elapsed = time.monotonic() - start
            if member and elapsed + 1.15 * elapsed / member > 4040:
                break
            memory = member % 4 != 1 and n >= 4
            bins = (16, 24, 32, 20)[member % 4]
            levels = torch.linspace(0, 1, bins + 1, device=self.device)
            knots = torch.quantile(x[:, :raw.shape[1]], levels, dim=0).T
            model = _Network(knots, 192, memory).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.012)
            epochs = 115 if memory else 150
            batch = min(192, max(1, n // 2))
            average = None
            count = 0
            for epoch in range(epochs):
                model.train()
                phase = epoch / max(1, epochs - 1)
                lr = 0.0015 * min(1.0, (epoch + 1) / 4) * (
                    0.06 + 0.94 * (1 + math.cos(math.pi * phase)) * 0.5)
                for group in opt.param_groups:
                    group["lr"] = lr
                order = torch.randperm(n, device=self.device)
                for first in range(0, n, batch):
                    idx = order[first:first + batch]
                    h = model.encode(x[idx])
                    if memory:
                        # Sample support independently of labels and exclude all queries.
                        m = len(idx)
                        support_count = min(n - m, 2048 if epoch < 30 else 4096)
                        offset = torch.randint(n - m, (), device=self.device)
                        loc = (positions[:support_count] + offset) % (n - m)
                        support = order[loc + (loc >= first).long() * m]
                        # The full support encoder is needed only for neighbor selection.
                        with torch.no_grad():
                            sk = model.keys(model.encode(x[support]))
                        q = model.keys(h)
                        logits = model.classify(h, q, sk, y[support])
                    else:
                        logits = model.classify(h)
                    loss = F.cross_entropy(logits, y[idx], label_smoothing=0.025)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                if epoch >= int(0.73 * epochs) and epoch % 3 == 0:
                    with torch.no_grad():
                        count += 1
                        if average is None:
                            average = [p.detach().clone() for p in model.parameters()]
                        else:
                            for avg, p in zip(average, model.parameters()):
                                avg.lerp_(p.detach(), 1.0 / count)
                if time.monotonic() - start >= 4020:
                    break
            with torch.no_grad():
                if average is not None:
                    for p, avg in zip(model.parameters(), average):
                        p.copy_(avg)
                model.eval()
                bank = None
                if memory:
                    bank = torch.cat([model.keys(model.encode(chunk))
                                      for chunk in x.split(512)]).contiguous()
                self.models.append((model, bank))
            if time.monotonic() - start >= 4020:
                break
        return self

    @torch.inference_mode()
    def predict(self, X):
        a = torch.as_tensor(np.ascontiguousarray(X), device=self.device, dtype=torch.float32)
        if len(a) == 0:
            return np.empty(0, dtype=np.int64)
        predictions = []
        for chunk in a.split(32):
            size = len(chunk)
            if size < 32:
                chunk = torch.cat((chunk, chunk[-1:].expand(32 - size, -1)), dim=0)
            x = self._features(chunk)
            total = None
            for model, bank in self.models:
                h = model.encode(x)
                if model.memory:
                    logits = model.classify(h, model.keys(h), bank, self.labels)
                else:
                    logits = model.classify(h)
                probs = logits.softmax(1)
                total = probs if total is None else total + probs
            predictions.append(total[:size].argmax(1))
        return torch.cat(predictions).cpu().numpy()
