import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x, bins):
        continuous = self.continuous(x)
        probabilities = torch.linspace(0, 1, bins + 1, device=x.device)
        knots = torch.quantile(continuous, probabilities, dim=0).T.contiguous()
        self.left = knots[:, :-1].contiguous()
        self.width = (knots[:, 1:] - self.left).clamp_min(1e-4)
        self.mean = continuous.mean(0)
        self.std = continuous.std(0, unbiased=False).clamp_min(1.0)

    @staticmethod
    def continuous(x):
        elevation, aspect, slope, water, height, road = x[:, :6].unbind(1)
        fire = x[:, 9]
        angle = aspect * (math.pi / 180)
        grade = slope * (math.pi / 180)
        return torch.cat((
            x[:, :10],
            torch.stack((
                torch.sin(angle), torch.cos(angle),
                torch.sin(grade) * torch.sin(angle),
                torch.sin(grade) * torch.cos(angle),
                elevation - height, torch.hypot(water, height),
                torch.atan2(height, water.clamp_min(1)),
                road - fire, road + fire,
                x[:, 6] - x[:, 8], x[:, 7] - x[:, 6],
            ), dim=1),
        ), dim=1)

    def __call__(self, x):
        values = self.continuous(x)
        ramps = ((values.unsqueeze(-1) - self.left) / self.width).clamp_(0, 1)
        scaled = ((values - self.mean) / self.std).clamp_(-7, 7)
        soil = x[:, 14:54]
        climate = torch.stack((
            soil[:, :6].sum(1), soil[:, 6:8].sum(1),
            soil[:, 8:13].sum(1), soil[:, 13:15].sum(1),
            soil[:, 15:17].sum(1), soil[:, 17:34].sum(1),
            soil[:, 34:40].sum(1),
        ), dim=1)
        return torch.cat((scaled, ramps.flatten(1), x[:, 10:] * 3, climate * 2), dim=1)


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
    def __init__(self, inputs, width, neighbors, dropout):
        super().__init__()
        self.neighbors = neighbors
        self.stem = nn.Linear(inputs, width)
        self.encoder = _Block(width, dropout)
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48))
        self.temperature = nn.Parameter(torch.tensor(3.8))
        self.label_value = nn.Embedding(7, width)
        self.delta = nn.Sequential(nn.Linear(48, width), nn.SiLU(), nn.Linear(width, width))
        self.output = nn.Sequential(
            _Block(width, dropout), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 7)
        )
        self.vote_scale = nn.Parameter(torch.tensor(0.5))

    def encode(self, x):
        h = self.encoder(self.stem(x))
        return h, F.normalize(self.key(h), dim=1)

    def classify(self, h, q, bank, labels, exclude=None):
        similarity = q @ bank.T
        if exclude is not None:
            similarity.scatter_(1, exclude[:, None], -2.0)
        scores, indices = similarity.topk(self.neighbors, dim=1)
        weights = (scores * self.temperature.clamp(1, 5).exp()).softmax(1)
        neighbor_labels = labels[indices]
        values = self.label_value(neighbor_labels) + self.delta(q[:, None] - bank[indices])
        context = (weights.unsqueeze(2) * values).sum(1)
        votes = (F.one_hot(neighbor_labels, 7) * weights.unsqueeze(2)).sum(1)
        return self.output(h + context) + self.vote_scale * (votes + 0.025).log()


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            index = torch.cuda.current_device()
            self.device = torch.device("cuda", index)
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            budget = min(40 * 2**30, free_bytes - 4 * 2**30)
            if budget <= 0:
                raise RuntimeError("Insufficient free CUDA memory for the required reserve")
            torch.cuda.set_per_process_memory_fraction(budget / total_bytes, index)
            torch.backends.cuda.matmul.allow_tf32 = False
        else:
            self.device = torch.device("cpu")
        raw = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32), device=self.device
        )
        labels = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64), device=self.device
        )
        self.labels = labels
        self.members = []
        n = len(labels)
        settings = ((16, 160, 24, 0.12), (24, 192, 32, 0.16),
                    (12, 192, 16, 0.10), (32, 160, 24, 0.15),
                    (20, 192, 32, 0.13))
        for bins, width, neighbors, dropout in settings:
            if self.members and time.monotonic() - start > 3840:
                break
            transform = _Features(raw, bins)
            x = transform(raw)
            model = _Network(x.shape[1], width, min(neighbors, n - 1), dropout).to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.015)
            epochs = 100
            for epoch in range(epochs):
                lr = 0.00125 * min(1.0, (epoch + 1) / 4) * (
                    0.10 + 0.90 * (1 + math.cos(math.pi * epoch / epochs)) / 2
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                order = torch.randperm(n, device=self.device)
                for ids in order.split(256):
                    with torch.no_grad():
                        pool = torch.randperm(n, device=self.device)[:min(n, 4096)]
                        candidate_keys = model.encode(x[pool])[1]
                        search_keys = model.encode(x[ids])[1]
                        similarities = search_keys @ candidate_keys.T
                        similarities.masked_fill_(ids[:, None] == pool[None, :], -2.0)
                        selected = pool[similarities.topk(model.neighbors, dim=1).indices]
                        bank_ids = selected.flatten().unique()
                    h, q = model.encode(x[ids])
                    bank = model.encode(x[bank_ids])[1]
                    scores = q @ bank.T
                    scores = scores.masked_fill(ids[:, None] == bank_ids[None, :], -2.0)
                    indices = scores.topk(model.neighbors, dim=1).indices
                    weights = (scores.gather(1, indices) *
                               model.temperature.clamp(1, 5).exp()).softmax(1)
                    nearby = labels[bank_ids[indices]]
                    values = model.label_value(nearby) + model.delta(q[:, None] - bank[indices])
                    votes = (F.one_hot(nearby, 7) * weights.unsqueeze(2)).sum(1)
                    logits = model.output(h + (weights.unsqueeze(2) * values).sum(1))
                    logits = logits + model.vote_scale * (votes + 0.025).log()
                    loss = F.cross_entropy(logits, labels[ids], label_smoothing=0.025)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    optimizer.step()
                if time.monotonic() - start > 4050:
                    break
            model.eval()
            with torch.no_grad():
                bank = torch.cat([model.encode(chunk)[1] for chunk in x.split(512)])
            self.members.append((transform, model, bank))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 32):
            chunk = np.ascontiguousarray(X[start:start + 32], dtype=np.float32)
            size = len(chunk)
            raw = torch.zeros((32, 54), device=self.device)
            raw[:size].copy_(torch.from_numpy(chunk))
            probabilities = torch.zeros((32, 7), device=self.device)
            for transform, model, bank in self.members:
                h, q = model.encode(transform(raw))
                probabilities.add_(model.classify(h, q, bank, self.labels).softmax(1))
            result[start:start + size] = probabilities[:size].argmax(1).cpu().numpy()
        return result
