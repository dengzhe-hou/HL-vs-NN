import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _terrain(x):
    elevation, aspect, slope, water, rise, road, morning, noon, afternoon, fire = x[:, :10].unbind(1)
    angle = aspect * (math.pi / 180.0)
    grade = slope * (math.pi / 180.0)
    water_distance = torch.hypot(water, rise)
    return torch.stack((
        elevation, aspect, slope, water, rise, road, morning, noon, afternoon, fire,
        elevation - rise, water_distance, torch.atan2(rise, water + 1.0),
        angle.sin(), angle.cos(), grade.sin() * angle.sin(),
        grade.sin() * angle.cos(), morning - afternoon,
        torch.minimum(road, fire), road - fire, road + fire,
        torch.log1p(road.clamp_min(0)) - torch.log1p(fire.clamp_min(0)),
    ), dim=1)


class _Encoder(nn.Module):
    def __init__(self, n_features, width, key_size, dropout):
        super().__init__()
        self.input = nn.Linear(n_features, width)
        self.norm = nn.LayerNorm(width)
        self.hidden = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.key = nn.Linear(width, key_size)
        self.query_norm = nn.LayerNorm(width)
        self.label = nn.Embedding(7, width)
        self.delta = nn.Sequential(
            nn.Linear(key_size, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width * 2, 7)
        )
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.vote_weight = nn.Parameter(torch.tensor(0.6))

    def encode(self, x):
        h = self.input(x)
        h = h + self.hidden(self.norm(h))
        key = F.normalize(self.key(self.query_norm(h)), dim=-1)
        return h, key

    def classify(self, h, key, neighbor_keys, labels):
        difference = key[:, None] - neighbor_keys
        distance = difference.square().sum(-1)
        weight = (-distance * self.log_scale.clamp(0.0, 5.0).exp()).softmax(-1)
        values = self.label(labels) + self.delta(difference)
        context = (values * F.dropout(weight, 0.12, self.training)[:, :, None]).sum(1)
        votes = (F.one_hot(labels, 7).to(weight.dtype) * weight[:, :, None]).sum(1)
        return self.output(h + context) + self.vote_weight * (votes + 0.015).log()


class Classifier:
    def _raw(self, X):
        if isinstance(X, np.ndarray) and any(s < 0 for s in X.strides):
            X = X.copy()
        return torch.as_tensor(X, dtype=torch.float32, device=self.device)

    def _features(self, raw):
        numeric = _terrain(raw)
        linear = ((numeric - self.center) / self.scale).clamp(-8, 8)
        bins = ((numeric[:, :, None] - self.lower) * self.inv_width).clamp(0, 1)
        soil = raw[:, 14:54]
        grouped = torch.stack([soil[:, a:b].sum(1) for a, b in
                               ((0, 6), (6, 9), (9, 13), (14, 17),
                                (17, 18), (18, 21), (21, 23), (23, 34),
                                (34, 40))], dim=1)
        return torch.cat((linear, bins.flatten(1), raw[:, 10:54] * 3, grouped * 2), 1)

    @staticmethod
    def _logits(model, x, bank, bank_y, neighbors):
        h, query = model.encode(x)
        idx = (query @ bank.T).topk(neighbors, dim=1).indices
        return model.classify(h, query, bank[idx], bank_y[idx])

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        raw = self._raw(X_train)
        y = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device, dtype=torch.long)
        numeric = _terrain(raw)
        self.center = numeric.mean(0)
        self.scale = numeric.std(0, unbiased=False).clamp_min(1e-4)
        edges = torch.quantile(numeric, torch.linspace(0, 1, 33, device=self.device), dim=0).T
        self.lower = edges[:, :-1].contiguous()
        self.inv_width = (edges[:, 1:] - self.lower).clamp_min(0.0001).reciprocal()
        x = self._features(raw)
        self.bank_y = y
        self.members = []
        configurations = ((128, 64, 24, 0.09), (160, 80, 40, 0.12),
                          (160, 64, 16, 0.08), (128, 96, 32, 0.14),
                          (192, 80, 24, 0.10))
        for width, key_size, neighbors, dropout in configurations:
            order = torch.randperm(len(y), device=self.device)
            hold = max(1, len(y) // 16)
            valid, train = order[:hold], order[hold:]
            model = _Encoder(x.size(1), width, key_size, dropout).to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.025)
            best_loss = float("inf")
            best_state = None
            stale = 0
            pool_size = min(2304, len(train))
            for epoch in range(150):
                model.train()
                rate = 0.0012 * min(1.0, (epoch + 1) / 4)
                rate *= 0.18 + 0.82 * (1 + math.cos(math.pi * epoch / 150)) / 2
                optimizer.param_groups[0]["lr"] = rate
                shuffled = train[torch.randperm(len(train), device=self.device)]
                for batch in shuffled.split(192):
                    pool = train[torch.randperm(len(train), device=self.device)[:pool_size]]
                    h, query = model.encode(x[batch])
                    with torch.no_grad():
                        model.eval()
                        _, pool_keys = model.encode(x[pool])
                        similarities = query.detach() @ pool_keys.T
                        similarities.masked_fill_(batch[:, None] == pool[None, :], -float("inf"))
                        idx = similarities.topk(neighbors, dim=1).indices
                        selected = pool[idx]
                        unique, inverse = selected.flatten().unique(return_inverse=True)
                    _, active_keys = model.encode(x[unique])
                    model.train()
                    neighbor_keys = active_keys[inverse].reshape(len(batch), neighbors, key_size)
                    logits = model.classify(h, query, neighbor_keys, y[selected])
                    loss = F.cross_entropy(logits, y[batch], label_smoothing=0.015)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 4.0)
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    bank = torch.cat([model.encode(x[part])[1] for part in train.split(1024)])
                    train_y = y[train]
                    logits = torch.cat([self._logits(model, x[part], bank, train_y, neighbors)
                                        for part in valid.split(192)])
                    valid_loss = F.cross_entropy(logits, y[valid]).item()
                if valid_loss < best_loss - 0.0003:
                    best_loss = valid_loss
                    best_state = {name: value.detach().clone()
                                  for name, value in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                if epoch >= 54 and stale >= 24:
                    break
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                bank = torch.cat([model.encode(part)[1] for part in x.split(1024)])
            self.members.append((model, bank, neighbors))
        return self

    @torch.inference_mode()
    def predict(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)
        results = []
        for start in range(0, len(X), 32):
            raw = self._raw(X[start:start + 32])
            count = len(raw)
            if count < 32:
                raw = torch.cat((raw, raw[-1:].expand(32 - count, -1)), 0)
            x = self._features(raw)
            scores = sum(self._logits(model, x, bank, self.bank_y, neighbors).softmax(1)
                         for model, bank, neighbors in self.members)
            results.append(scores[:count].argmax(1))
        return torch.cat(results).cpu().numpy()
