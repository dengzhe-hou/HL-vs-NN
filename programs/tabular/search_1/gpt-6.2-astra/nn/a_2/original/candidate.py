import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Terrain:
    def __init__(self, raw, bins):
        values = self.continuous(raw)
        quantiles = torch.linspace(0, 1, bins + 1, device=raw.device)
        knots = torch.quantile(values, quantiles, dim=0).T.contiguous()
        self.left = knots[:, :-1].contiguous()
        self.width = (knots[:, 1:] - self.left).clamp_min(1e-5)
        self.mean = values.mean(0)
        self.std = values.std(0, unbiased=False).clamp_min(0.025)

    @staticmethod
    def continuous(raw):
        elev, aspect, slope, water, height, road, morning, noon, evening, fire = (
            raw[:, :10].unbind(1)
        )
        angle = aspect * (math.pi / 180)
        grade = slope * (math.pi / 180)
        east = angle.sin()
        north = angle.cos()
        return torch.cat((
            raw[:, :10],
            torch.stack((
                east, north, grade.sin() * east, grade.sin() * north,
                elev - height, torch.hypot(water, height),
                torch.atan2(height, water.clamp_min(1)),
                road - fire, road + fire, road - water, fire - water,
                morning - evening, noon - morning,
            ), 1),
        ), 1)

    def __call__(self, raw):
        values = self.continuous(raw)
        ramps = ((values.unsqueeze(2) - self.left) / self.width).clamp_(0, 1)
        scaled = ((values - self.mean) / self.std).clamp_(-8, 8)
        soil = raw[:, 14:]
        groups = torch.stack((
            soil[:, :6].sum(1), soil[:, 6:8].sum(1),
            soil[:, 8:13].sum(1), soil[:, 13:15].sum(1),
            soil[:, 15:17].sum(1), soil[:, 17:34].sum(1),
            soil[:, 34:].sum(1),
        ), 1)
        return torch.cat((scaled, ramps.flatten(1), raw[:, 10:] * 3, groups * 2), 1)


def _local_coordinates(raw):
    elev, aspect, slope, water, height, road = raw[:, :6].unbind(1)
    fire = raw[:, 9]
    angle = aspect * (math.pi / 180)
    return torch.stack((
        (elev - 2500) / 50, (road - 2000) / 160, (fire - 2000) / 160,
        water / 100, height / 35, slope / 10,
        slope * angle.sin() / 12, slope * angle.cos() / 12,
    ), 1)


def _local_keys(raw, coords, variant):
    if variant == 0:
        scales = (1, 1, 1, 0.65, 0.35, 0.15, 0.2, 0.2)
        soil_weight = 0.6
    else:
        scales = (1, 0.8, 0.8, 0.8, 0.6, 0.3, 0.55, 0.55)
        soil_weight = 1.35
    return torch.cat((
        coords * coords.new_tensor(scales), raw[:, 10:14] * 12,
        raw[:, 14:] * soil_weight,
    ), 1)


def _local_search(query, bank, norm, count, exclude=None):
    score = 2 * (query @ bank.T) - norm
    if exclude is not None:
        score.scatter_(1, exclude[:, None], -float("inf"))
    return score.topk(count, dim=1).indices


class _Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )

    def forward(self, x):
        return x + self.layers(x)


class _ClassifierNet(nn.Module):
    def __init__(self, n_features, width, dropout):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, width), _Residual(width, dropout),
        )
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48))
        self.temperature = nn.Parameter(torch.tensor(3.9))
        self.pair = nn.Sequential(nn.Linear(25, 64), nn.SiLU(), nn.Linear(64, 4))
        self.label_value = nn.Embedding(7, 48)
        self.delta = nn.Sequential(nn.Linear(48, 64), nn.SiLU(), nn.Linear(64, 48))
        self.context = nn.Linear(4 * 48, width)
        self.output = nn.Sequential(
            _Residual(width, dropout), nn.LayerNorm(width), nn.SiLU(),
            nn.Linear(width, 7),
        )
        self.gate = nn.Linear(width, 4)
        self.vote_scale = nn.Parameter(torch.tensor(0.8))
        self.register_buffer("metric_prior", torch.tensor([1.0, 0.15, 0.45, 0.75]))
        self.register_buffer("local_prior", torch.tensor([0.0, 1.0, 0.6, 0.2]))

    def encode(self, features):
        hidden = self.encoder(features)
        return hidden, F.normalize(self.key(hidden), dim=1)

    def forward(self, hidden, query, neighbors, labels, differences, same_soil):
        signed = differences.sign() * differences.abs().log1p()
        sim = (query[:, None] * neighbors).sum(2)
        learned_distance = (1 - sim).clamp_min(0)
        pair_features = torch.cat((
            signed, signed.abs(), signed[:, :, :6].square(),
            same_soil.unsqueeze(2), learned_distance.unsqueeze(2),
            (signed[:, :, 1] * signed[:, :, 2]).unsqueeze(2),
        ), 2)
        local_distance = (
            differences[:, :, :3].square().sum(2)
            + 0.4 * differences[:, :, 3].square()
            + 0.15 * differences[:, :, 4].square()
        ).clamp_min(1e-8).sqrt()
        scores = (
            self.pair(pair_features)
            - self.temperature.clamp(2, 5).exp() * learned_distance[:, :, None]
            * self.metric_prior
            - local_distance[:, :, None] * self.local_prior
        )
        weights = scores.softmax(1).transpose(1, 2)
        votes = weights @ F.one_hot(labels, 7).to(weights.dtype)
        values = self.label_value(labels) + self.delta(query[:, None] - neighbors)
        context = self.context((weights @ values).flatten(1))
        mixture = (self.gate(hidden).softmax(1)[:, :, None] * votes).sum(1)
        return self.output(hidden + context) + self.vote_scale * (mixture + 0.015).log()


class Classifier:
    @staticmethod
    def _raw(x, device):
        return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device=device)

    @staticmethod
    @torch.no_grad()
    def _bank(model, features):
        model.eval()
        return torch.cat([model.encode(part)[1] for part in features.split(1024)])

    def _logits(self, model, h, q, bank, indices, coords, soil):
        return model(
            h, q, bank[indices], self.labels[indices],
            coords[:, None] - self.coords[indices],
            (soil[:, None] == self.soil[indices]).to(q.dtype),
        )

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            budget = min(40 * 2**30, free - 4 * 2**30)
            if budget <= 0:
                raise RuntimeError("Insufficient available GPU memory")
            torch.cuda.set_per_process_memory_fraction(budget / total)
            torch.backends.cuda.matmul.allow_tf32 = False

        raw = self._raw(X_train, self.device)
        self.labels = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64), device=self.device
        )
        self.coords = _local_coordinates(raw)
        self.soil = raw[:, 14:].argmax(1)
        self.members = []
        self.local_banks = []
        n = len(raw)
        all_ids = torch.arange(n, device=self.device)
        pool_size = min(64, n - 1)
        local_ids = []
        for variant in range(2):
            keys = _local_keys(raw, self.coords, variant)
            norm = keys.square().sum(1)
            self.local_banks.append((keys, norm))
            local_ids.append(torch.cat([
                _local_search(keys[ids], keys, norm, pool_size, ids)
                for ids in all_ids.split(384)
            ]))

        settings = (
            (16, 160, 0.12, 0), (24, 192, 0.14, 1),
            (12, 192, 0.10, 1), (28, 160, 0.16, 0),
            (20, 192, 0.13, 0), (18, 160, 0.12, 1),
        )
        for bins, width, dropout, variant in settings:
            if self.members and time.monotonic() - start > 3750:
                break
            transform = _Terrain(raw, bins)
            features = transform(raw)
            model = _ClassifierNet(features.shape[1], width, dropout).to(self.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.0012, weight_decay=0.02
            )
            epochs = 100
            keep = min(24, pool_size)
            candidates = min(36, pool_size)
            for epoch in range(epochs):
                bank = self._bank(model, features)
                model.train()
                lr = 0.0012 * min(1, (epoch + 1) / 4) * (
                    0.07 + 0.93 * (1 + math.cos(math.pi * epoch / epochs)) / 2
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                order = torch.randperm(n, device=self.device)
                for step, ids in enumerate(order.split(256)):
                    if step and step % 12 == 0:
                        bank = self._bank(model, features)
                        model.train()
                    h, q = model.encode(features[ids])
                    with torch.no_grad():
                        scores = q.detach() @ bank.T
                        scores.scatter_(1, ids[:, None], -float("inf"))
                        learned = scores.topk(candidates, dim=1).indices
                        local = local_ids[variant][ids, :candidates]
                        if step % 4:
                            ranks = torch.arange(candidates, device=self.device)
                            def sample(pool):
                                priority = ranks + 13 * torch.rand(
                                    pool.shape, device=self.device
                                )
                                return pool.gather(1, priority.topk(
                                    keep, largest=False, dim=1
                                ).indices)
                            learned, local = sample(learned), sample(local)
                        indices = torch.cat((learned[:, :keep], local[:, :keep]), 1)
                    logits = self._logits(
                        model, h, q, bank, indices, self.coords[ids], self.soil[ids]
                    )
                    loss = F.cross_entropy(logits, self.labels[ids], label_smoothing=0.025)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3)
                    optimizer.step()
                if time.monotonic() - start > 4050:
                    break
            bank = self._bank(model, features)
            self.members.append((transform, model, bank, variant, keep))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        batch = 16
        for offset in range(0, len(X), batch):
            values = self._raw(X[offset:offset + batch], self.device)
            size = len(values)
            raw = torch.zeros((batch, 54), device=self.device)
            raw[:size].copy_(values)
            coords = _local_coordinates(raw)
            soil = raw[:, 14:].argmax(1)
            local = []
            for variant, (keys, norm) in enumerate(self.local_banks):
                query = _local_keys(raw, coords, variant)
                local.append(_local_search(query, keys, norm, self.members[0][4]))
            probabilities = raw.new_zeros((batch, 7))
            for transform, model, bank, variant, keep in self.members:
                h, q = model.encode(transform(raw))
                learned = (q @ bank.T).topk(keep, dim=1).indices
                indices = torch.cat((learned, local[variant]), 1)
                logits = self._logits(model, h, q, bank, indices, coords, soil)
                probabilities.add_(logits.softmax(1))
            result[offset:offset + size] = probabilities[:size].argmax(1).cpu().numpy()
        return result
