import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Terrain:
    def __init__(self, raw, bins, spatial_scales):
        values = self.values(raw)
        levels = torch.linspace(0, 1, bins + 1, device=raw.device)
        edges = torch.quantile(values, levels, dim=0).T.contiguous()
        self.left = edges[:, :-1]
        self.width = (edges[:, 1:] - self.left).clamp_min(1e-4)
        self.mean = values.mean(0)
        self.std = values.std(0, unbiased=False).clamp_min(0.02)
        self.spatial_scales = raw.new_tensor(spatial_scales)

    @staticmethod
    def values(raw):
        elevation, aspect, slope, water, height, road, morning, noon, evening, fire = (
            raw[:, :10].unbind(1)
        )
        angle = aspect * (math.pi / 180.0)
        grade = slope * (math.pi / 180.0)
        extra = torch.stack((
            angle.sin(), angle.cos(),
            grade.sin() * angle.sin(), grade.sin() * angle.cos(),
            elevation - height, torch.hypot(water, height),
            torch.atan2(height, water.clamp_min(1)),
            road - fire, road + fire, torch.minimum(road, fire),
            morning - evening, noon - morning,
        ), 1)
        return torch.cat((raw[:, :10], extra), 1)

    def encode(self, raw):
        values = self.values(raw)
        ramps = ((values[:, :, None] - self.left) / self.width).clamp_(0, 1)
        soil = raw[:, 14:]
        groups = torch.stack(tuple(
            soil[:, start:end].sum(1)
            for start, end in ((0, 6), (6, 8), (8, 13), (13, 15),
                               (15, 17), (17, 34), (34, 40))
        ), 1)
        features = torch.cat((
            ((values - self.mean) / self.std).clamp(-8, 8),
            ramps.flatten(1), raw[:, 10:] * 3, groups * 2,
        ), 1)
        return features

    def location(self, raw):
        return torch.cat((
            (raw[:, (0, 3, 4, 5, 9)] - raw.new_tensor((2700, 200, 30, 2000, 1800)))
            / self.spatial_scales,
            raw[:, 10:14] * 6,
        ), 1)

    @staticmethod
    def descriptors(raw):
        angle = raw[:, 1] * (math.pi / 180)
        grade = (raw[:, 2] * (math.pi / 180)).sin()
        continuous = torch.stack((
            raw[:, 0] / 30, raw[:, 3] / 75, raw[:, 4] / 20,
            raw[:, 5] / 90, raw[:, 9] / 90,
            grade * angle.sin() * 6, grade * angle.cos() * 6,
        ), 1)
        return torch.cat((continuous, raw[:, 10:14].argmax(1, keepdim=True),
                          raw[:, 14:].argmax(1, keepdim=True)), 1)


class _Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width * 2, width),
        )

    def forward(self, x):
        return x + self.layers(x)


class _ForestNet(nn.Module):
    def __init__(self, inputs, width, dropout):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(inputs, width), _Residual(width, dropout))
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48))
        self.pair = nn.Sequential(nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 2))
        self.temperature = nn.Parameter(torch.tensor([3.6, 2.6]))
        self.label_values = nn.Embedding(7, 48)
        self.delta = nn.Sequential(nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 48))
        self.context = nn.Linear(96, width)
        self.output = nn.Sequential(
            _Residual(width, dropout), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 7)
        )
        self.gate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
        self.vote_scale = nn.Parameter(torch.tensor(0.8))

    def encode(self, x):
        hidden = self.encoder(x)
        return hidden, F.normalize(self.key(hidden), dim=-1)

    def read(self, hidden, query, keys, descriptor, others, labels, k):
        diff = descriptor[:, None, :7] - others[:, :, :7]
        magnitude = diff.abs().log1p()
        pair_input = torch.cat((
            magnitude, diff.sign() * magnitude,
            (descriptor[:, None, 7:] == others[:, :, 7:]).to(diff.dtype),
        ), -1)
        bias = self.pair(pair_input)
        similarity = (query[:, None] * keys).sum(-1)
        temps = self.temperature.clamp(1, 5).exp()
        geo_distance = magnitude[:, k:, [0, 1, 3, 4]].mean(-1)
        semantic = (temps[0] * similarity[:, :k] + bias[:, :k, 0]).softmax(1)
        spatial = (temps[1] * similarity[:, k:] + bias[:, k:, 1] - geo_distance).softmax(1)
        weights = torch.cat((semantic, spatial), 1).unsqueeze(-1)
        value = self.label_values(labels) + self.delta(query[:, None] - keys)
        weighted = weights * value
        context = torch.cat((weighted[:, :k].sum(1), weighted[:, k:].sum(1)), 1)
        votes = weights * F.one_hot(labels, 7)
        mixture = self.gate(hidden).softmax(1)
        vote = mixture[:, :1] * votes[:, :k].sum(1) + mixture[:, 1:] * votes[:, k:].sum(1)
        return self.output(hidden + self.context(context)) + self.vote_scale * (vote + 0.018).log()


def _spatial_neighbors(query, bank, count, exclude=None):
    distance = torch.cdist(query, bank, compute_mode="donot_use_mm_for_euclid_dist")
    if exclude is not None:
        distance.scatter_(1, exclude[:, None], float("inf"))
    return distance.topk(count, largest=False, sorted=True).indices


def _key_neighbors(query, bank, count, exclude=None):
    score = query @ bank.T
    if exclude is not None:
        score.scatter_(1, exclude[:, None], -2.0)
    return score.topk(count, sorted=True).indices


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            budget = min(40 * 2**30, free - 4 * 2**30)
            if budget <= 0:
                raise RuntimeError("Insufficient free GPU memory")
            torch.cuda.set_per_process_memory_fraction(budget / total)
            torch.backends.cuda.matmul.allow_tf32 = False
        raw = torch.as_tensor(np.ascontiguousarray(X_train, dtype=np.float32), device=self.device)
        self.labels = torch.as_tensor(np.ascontiguousarray(y_train, dtype=np.int64),
                                      device=self.device)
        self.descriptors = _Terrain.descriptors(raw)
        self.members = []
        n = len(raw)
        rows = torch.arange(n, device=self.device)
        settings = (
            (20, 160, 24, .10, (65, 210, 85, 250, 250)),
            (28, 192, 32, .14, (80, 250, 100, 180, 180)),
            (14, 160, 20, .12, (45, 160, 65, 300, 300)),
            (24, 192, 24, .16, (65, 180, 100, 220, 220)),
            (32, 160, 32, .12, (55, 260, 80, 200, 200)),
            (16, 192, 24, .14, (85, 180, 75, 240, 240)),
        )
        durations = []
        for bins, width, neighbor_count, dropout, scales in settings:
            member_start = time.monotonic()
            remaining = start + 4150 - member_start
            if durations and remaining < .65 * np.median(durations):
                break
            transform = _Terrain(raw, bins, scales)
            x = transform.encode(raw)
            location = transform.location(raw)
            k = min(neighbor_count, n - 1)
            pool_count = min(n - 1, k + 12)
            spatial_pool = torch.cat([
                _spatial_neighbors(location[ids], location, pool_count, ids)
                for ids in rows.split(256)
            ])
            model = _ForestNet(x.shape[1], width, dropout).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.016)
            epochs = 95
            if durations:
                epochs = min(epochs, max(1, int(90 * remaining / np.median(durations))))
            for epoch in range(epochs):
                lr = .0012 * min(1, (epoch + 1) / 4) * (
                    .065 + .935 * (1 + math.cos(math.pi * epoch / epochs)) / 2
                )
                for group in opt.param_groups:
                    group["lr"] = lr
                model.eval()
                with torch.no_grad():
                    bank = torch.cat([model.encode(batch)[1] for batch in x.split(512)])
                model.train()
                for ids in torch.randperm(n, device=self.device).split(192):
                    hidden, query = model.encode(x[ids])
                    with torch.no_grad():
                        near = _key_neighbors(query.detach(), bank, pool_count, ids)
                        geo = spatial_pool[ids]
                        if epoch < .85 * epochs and pool_count > k:
                            keep = torch.rand(near.shape, device=self.device).topk(k).indices
                            near = near.gather(1, keep)
                            keep = torch.rand(geo.shape, device=self.device).topk(k).indices
                            geo = geo.gather(1, keep)
                        else:
                            near = near[:, :k]
                            geo = geo[:, :k]
                        indices = torch.cat((near, geo), 1)
                    unique, inverse = indices.flatten().unique(return_inverse=True)
                    keys = model.encode(x[unique])[1]
                    logits = model.read(hidden, query, keys[inverse.view_as(indices)],
                                        self.descriptors[ids], self.descriptors[indices],
                                        self.labels[indices], k)
                    loss = F.cross_entropy(logits, self.labels[ids], label_smoothing=.025)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.)
                    opt.step()
                    with torch.no_grad():
                        bank[unique] = keys.detach()
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= start + 4110:
                    break
            model.eval()
            with torch.no_grad():
                bank = torch.cat([model.encode(batch)[1] for batch in x.split(512)])
            self.members.append((transform, model, bank, location, k))
            durations.append(time.monotonic() - member_start)
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 16):
            chunk = np.ascontiguousarray(X[start:start + 16], dtype=np.float32)
            size = len(chunk)
            raw = torch.zeros((16, 54), device=self.device)
            raw[:size].copy_(torch.from_numpy(chunk))
            desc = _Terrain.descriptors(raw)
            probabilities = raw.new_zeros((16, 7))
            for transform, model, bank, location, k in self.members:
                hidden, query = model.encode(transform.encode(raw))
                near = _key_neighbors(query, bank, k)
                geo = _spatial_neighbors(transform.location(raw), location, k)
                indices = torch.cat((near, geo), 1)
                logits = model.read(hidden, query, bank[indices], desc,
                                    self.descriptors[indices], self.labels[indices], k)
                probabilities.add_(logits.softmax(1))
            result[start:start + size] = probabilities[:size].argmax(1).cpu().numpy()
        return result
