import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Terrain:
    def __init__(self, raw, bins):
        values = self.values(raw)
        levels = torch.linspace(0, 1, bins + 1, device=raw.device)
        knots = torch.quantile(values, levels, dim=0).T.contiguous()
        self.left = knots[:, :-1].contiguous()
        self.width = (knots[:, 1:] - self.left).clamp_min(1e-5)
        self.mean = values.mean(0)
        self.scale = values.std(0, unbiased=False).clamp_min(1e-4)

    @staticmethod
    def values(raw):
        elevation, aspect, slope, water, height, road, am, noon, pm, fire = raw[:, :10].unbind(1)
        angle = torch.deg2rad(aspect)
        grade = torch.deg2rad(slope)
        north = angle.cos()
        east = angle.sin()
        extra = torch.stack((
            north, east, grade.sin() * north, grade.sin() * east,
            elevation - height, torch.hypot(water, height),
            torch.atan2(height, water.clamp_min(1)),
            road - fire, road + fire, torch.minimum(road, fire),
            road - water, fire - water, pm - am, noon - (am + pm) * 0.5,
        ), dim=1)
        return torch.cat((raw[:, :10], extra), dim=1)

    def __call__(self, raw):
        values = self.values(raw)
        ramps = ((values[:, :, None] - self.left) / self.width).clamp_(0, 1)
        scaled = ((values - self.mean) / self.scale).clamp_(-6, 6)
        soil = raw[:, 14:54]
        bounds = (0, 6, 8, 13, 15, 17, 34, 40)
        zones = torch.stack([soil[:, a:b].sum(1) for a, b in zip(bounds, bounds[1:])], 1)
        return torch.cat((scaled, ramps.flatten(1), raw[:, 10:] * 3, zones * 2), 1)

    @staticmethod
    def location(raw, scales):
        # Nearby plots often have similar distances to both roads and fire points.
        elevation, water, height, road, fire = raw[:, [0, 3, 4, 5, 9]].unbind(1)
        coords = torch.stack((elevation - 2600, road - 2000, fire - 2000,
                              water - 200, elevation - height - 2600), 1)
        return torch.cat((coords / scales, raw[:, 10:14] * 5.0), 1)


class _Residual(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(2 * width, width),
        )

    def forward(self, x):
        return x + self.net(x)


class _TerrainNet(nn.Module):
    def __init__(self, inputs, width, dropout):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(inputs, width), _Residual(width, 0.0))
        self.key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48))
        self.label_embedding = nn.Embedding(7, 32)
        self.pair = nn.Sequential(nn.Linear(48 + 9, 80), nn.SiLU(), nn.Linear(80, 33))
        self.context = nn.Linear(78, width)
        self.output = nn.Sequential(_Residual(width, dropout), nn.LayerNorm(width),
                                    nn.SiLU(), nn.Linear(width, 7))
        self.log_temperature = nn.Parameter(torch.tensor(3.6))
        self.log_geo_scale = nn.Parameter(torch.tensor(0.0))
        self.vote_mix = nn.Linear(width, 2)

    def encode(self, x):
        h = self.encoder(x)
        return h, F.normalize(self.key(h), dim=-1)

    def forward(self, h, keys, locations, neighbor_keys, neighbor_locations, labels, split):
        key_diff = keys[:, None] - neighbor_keys
        geo_diff = locations[:, None] - neighbor_locations
        distance = geo_diff.square().sum(-1).clamp_min(1e-8).sqrt()
        adjustment = self.pair(torch.cat((key_diff, geo_diff.clamp(-6, 6)), -1))
        values = self.label_embedding(labels) + adjustment[:, :, 1:]
        learned = -0.5 * self.log_temperature.clamp(1.0, 5.0).exp() * key_diff.square().sum(-1)
        spatial = -self.log_geo_scale.clamp(-2, 2).exp() * distance
        logits = adjustment[:, :, 0]
        scores = (logits[:, :split] + learned[:, :split] + 0.2 * spatial[:, :split],
                  logits[:, split:] + spatial[:, split:] + 0.3 * learned[:, split:])
        pieces = []
        votes = []
        one_hot = F.one_hot(labels, 7).to(h.dtype)
        for score, value, target in zip(scores, values.split([split, values.size(1) - split], 1),
                                        one_hot.split([split, values.size(1) - split], 1)):
            if self.training:
                dropped = torch.rand_like(score) < 0.12
                dropped[:, 0] = False
                score = score.masked_fill(dropped, -1e4)
            weight = score.softmax(1).unsqueeze(1)
            vote = weight.bmm(target).squeeze(1)
            pieces.extend((weight.bmm(value).squeeze(1), vote))
            votes.append((vote + 0.018).log())
        mix = self.vote_mix(h).sigmoid()
        return (self.output(h + self.context(torch.cat(pieces, 1)))
                + mix[:, :1] * votes[0] + mix[:, 1:] * votes[1])


def _nearest(query, bank, norms, count, exclude=None):
    scores = (query @ bank.T) * 2 - norms
    if exclude is not None:
        scores.scatter_(1, exclude[:, None], -torch.inf)
    return scores.topk(count, dim=1).indices


class Classifier:
    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info()
            allowed = min(40 * 2**30, free - 4 * 2**30)
            if allowed <= 0:
                raise RuntimeError("Insufficient free GPU memory")
            torch.cuda.set_per_process_memory_fraction(allowed / total)
            torch.backends.cuda.matmul.allow_tf32 = False
        raw = torch.as_tensor(np.ascontiguousarray(X_train, dtype=np.float32), device=self.device)
        labels = torch.as_tensor(np.ascontiguousarray(y_train, dtype=np.int64), device=self.device)
        self.labels = labels
        self.members = []
        settings = (
            (20, 160, 24, 24, (70, 180, 180, 110, 90)),
            (28, 192, 32, 20, (90, 130, 130, 150, 130)),
            (16, 160, 20, 32, (55, 240, 240, 90, 80)),
            (32, 192, 32, 24, (80, 155, 155, 125, 100)),
            (24, 192, 24, 32, (65, 200, 200, 130, 95)),
            (14, 160, 28, 20, (75, 160, 160, 100, 110)),
        )
        n = len(raw)
        all_ids = torch.arange(n, device=self.device)
        for member, (bins, width, nk, ng, distances) in enumerate(settings):
            if member and time.monotonic() - start > 3900:
                break
            nk, ng = min(n - 1, nk), min(n - 1, ng)
            transform = _Terrain(raw, bins)
            features = transform(raw)
            scales = raw.new_tensor(distances)
            locations = transform.location(raw, scales)
            norms = locations.square().sum(1)
            geographic = torch.cat([
                _nearest(locations[ids], locations, norms, ng, ids)
                for ids in all_ids.split(256)
            ])
            model = _TerrainNet(features.size(1), width, 0.12 + 0.02 * (member % 3)).to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.012)
            epochs = 105
            for epoch in range(epochs):
                lr = 0.00115 * min(1.0, (epoch + 1) / 4) * (
                    0.08 + 0.92 * (1 + math.cos(math.pi * epoch / epochs)) * 0.5
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr
                with torch.no_grad():
                    bank = torch.cat([model.encode(chunk)[1] for chunk in features.split(512)])
                    # Mine from the entire training set with a consistent encoder snapshot.
                    semantic = []
                    for ids in all_ids.split(256):
                        similarities = bank[ids] @ bank.T
                        similarities.scatter_(1, ids[:, None], -torch.inf)
                        semantic.append(similarities.topk(nk, dim=1).indices)
                    semantic = torch.cat(semantic)
                for ids in torch.randperm(n, device=self.device).split(192):
                    neighbors = torch.cat((semantic[ids], geographic[ids]), 1)
                    distinct, inverse = torch.unique(neighbors.flatten(), return_inverse=True)
                    h, keys = model.encode(features[ids])
                    candidate_keys = model.encode(features[distinct])[1]
                    logits = model(h, keys, locations[ids], candidate_keys[inverse.view_as(neighbors)],
                                   locations[neighbors], labels[neighbors], nk)
                    loss = F.cross_entropy(logits, labels[ids], label_smoothing=0.025)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    optimizer.step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() - start >= 4090:
                    break
            model.eval()
            with torch.no_grad():
                bank = torch.cat([model.encode(chunk)[1] for chunk in features.split(512)])
            self.members.append((transform, scales, locations, norms, model, bank, nk, ng))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        for start in range(0, len(X), 32):
            part = np.ascontiguousarray(X[start:start + 32], dtype=np.float32)
            raw = torch.zeros((32, 54), device=self.device)
            raw[:len(part)].copy_(torch.from_numpy(part))
            total = raw.new_zeros((32, 7))
            for transform, scales, locations, norms, model, bank, nk, ng in self.members:
                query_location = transform.location(raw, scales)
                h, keys = model.encode(transform(raw))
                semantic = (keys @ bank.T).topk(nk, dim=1).indices
                geographic = _nearest(query_location, locations, norms, ng)
                neighbors = torch.cat((semantic, geographic), 1)
                logits = model(h, keys, query_location, bank[neighbors],
                               locations[neighbors], self.labels[neighbors], nk)
                total.add_(logits.softmax(1))
            result[start:start + len(part)] = total[:len(part)].argmax(1).cpu().numpy()
        return result
