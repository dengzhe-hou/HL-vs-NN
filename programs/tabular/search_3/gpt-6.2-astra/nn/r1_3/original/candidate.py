import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Encoder(nn.Module):
    def __init__(self, x, bins, width, dropout):
        super().__init__()
        n_num = x.shape[1] - 44
        levels = torch.linspace(0, 1, bins + 1, device=x.device)
        cuts = torch.quantile(x[:, :n_num].contiguous(), levels, dim=0).T.contiguous()
        self.register_buffer("left", cuts[:, :-1].contiguous())
        self.register_buffer("inv_width", (cuts[:, 1:] - cuts[:, :-1]).clamp_min(0.025).reciprocal())
        self.first = nn.Linear(n_num * (bins + 1) + 44, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(width * 2, width),
            )
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(width)
        self.class_head = nn.Linear(width, 7)
        self.key_head = nn.Linear(width, 48)
        self.metric = nn.Parameter(torch.zeros(x.shape[1]))
        self.temperature = nn.Parameter(torch.tensor(0.0))
        self.mix = nn.Linear(width, 1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def encode(self, x):
        num = x[:, :self.left.shape[0]]
        pieces = ((num.unsqueeze(-1) - self.left) * self.inv_width).clamp(0, 1)
        h = self.first(torch.cat((x, pieces.flatten(1)), dim=1))
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        learned = F.normalize(self.key_head(h), dim=1, eps=1e-6) * 2.0
        raw = x * (0.65 * self.metric.clamp(-2, 2).exp())
        return torch.cat((raw, learned), dim=1), self.class_head(h), self.mix(h)

    def combine(self, logits, mix, distances, neighbor_labels):
        scale = self.temperature.clamp(-2.5, 2.5).exp()
        weights = torch.softmax(-distances * scale, dim=1)
        local = (weights.unsqueeze(-1) * neighbor_labels).sum(dim=1)
        direct = logits.softmax(dim=1)
        fraction = 0.05 + 0.9 * mix.sigmoid()
        return direct + fraction * (local - direct)


class Classifier:
    @staticmethod
    def _expand(x):
        elevation, aspect, slope, water, vertical, road, morning, noon, evening, fire = x[:, :10].unbind(1)
        radians = math.pi / 180
        angle = aspect * radians
        tilt = slope * radians
        return torch.stack((
            elevation, slope, water, vertical, road, morning, noon, evening, fire,
            angle.sin(), angle.cos(), tilt.sin() * angle.sin(), tilt.sin() * angle.cos(),
            elevation - vertical, torch.hypot(water, vertical),
            torch.atan2(vertical, water.clamp_min(1)),
            road + fire, road - fire, water + road, water + fire,
        ), dim=1)

    def _features(self, raw):
        num = ((self._expand(raw) - self.center) / self.spread).clamp(-6, 6)
        return torch.cat((num, raw[:, 10:14] * 2.5, raw[:, 14:] * 1.7), dim=1)

    @staticmethod
    @torch.no_grad()
    def _bank(net, x):
        net.eval()
        keys = torch.cat([net.encode(chunk)[0] for chunk in x.split(512)])
        return keys, keys.square().sum(dim=1)

    @staticmethod
    def _neighbors(keys, bank, norms, count, exclude=None):
        with torch.no_grad():
            scores = norms.unsqueeze(0) - 2 * (keys.detach() @ bank.T)
            if exclude is not None:
                scores.scatter_(1, exclude[:, None], float("inf"))
            indices = scores.topk(count, dim=1, largest=False).indices
        distances = (keys[:, None, :] - bank[indices]).square().sum(dim=2)
        return distances, indices

    def fit(self, X_train, y_train, seed):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        raw = torch.as_tensor(np.ascontiguousarray(X_train), device=self.device, dtype=torch.float32)
        y = torch.as_tensor(np.ascontiguousarray(y_train), device=self.device, dtype=torch.long)
        expanded = self._expand(raw)
        self.center = expanded.mean(0)
        self.spread = expanded.std(0, unbiased=False).clamp_min(0.01)
        x = self._features(raw)
        self.labels = F.one_hot(y, 7).float()
        self.members = []
        n = len(y)

        for member, (bins, width, dropout, count) in enumerate((
            (16, 192, 0.12, 48),
            (32, 192, 0.15, 64),
            (12, 224, 0.10, 32),
            (24, 192, 0.17, 48),
            (40, 160, 0.12, 40),
        )):
            torch.manual_seed(int(seed) + 997 * member)
            net = _Encoder(x, bins, width, dropout).to(self.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.015)
            epochs = 95
            averaged = None
            snapshots = 0
            for epoch in range(epochs):
                bank, norms = self._bank(net, x)
                net.train()
                phase = epoch / (epochs - 1)
                lr = 0.00012 + 0.00113 * (1 + math.cos(math.pi * phase)) / 2
                opt.param_groups[0]["lr"] = lr * min(1, (epoch + 1) / 4)
                for idx in torch.randperm(n, device=self.device).split(256):
                    keys, logits, mix = net.encode(x[idx])
                    direct_loss = F.cross_entropy(logits, y[idx], label_smoothing=0.025)
                    if n > 1:
                        distances, neighbors = self._neighbors(keys, bank, norms, min(n - 1, count), idx)
                        target_labels = self.labels[neighbors]
                        prob = net.combine(logits, mix, distances, target_labels)
                        joint_loss = F.nll_loss(prob.clamp_min(1e-8).log(), y[idx])
                        loss = joint_loss + 0.48 * direct_loss
                    else:
                        loss = direct_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 4.0)
                    opt.step()
                if epoch >= 68 and (epoch - 68) % 4 == 0:
                    snapshots += 1
                    with torch.no_grad():
                        if averaged is None:
                            averaged = [p.detach().clone() for p in net.parameters()]
                        else:
                            for avg, param in zip(averaged, net.parameters()):
                                avg.lerp_(param, 1 / snapshots)
            with torch.no_grad():
                for param, avg in zip(net.parameters(), averaged):
                    param.copy_(avg)
            bank, norms = self._bank(net, x)
            self.members.append((net, bank, norms, min(n, count)))
        return self

    @torch.inference_mode()
    def predict(self, X):
        output = np.empty(len(X), dtype=np.int64)
        block = 32
        for start in range(0, len(X), block):
            rows = np.ascontiguousarray(X[start:start + block], dtype=np.float32)
            size = len(rows)
            raw = torch.zeros((block, 54), device=self.device)
            raw[:size].copy_(torch.as_tensor(rows))
            x = self._features(raw)
            total = torch.zeros((block, 7), device=self.device)
            for net, bank, norms, count in self.members:
                keys, logits, mix = net.encode(x)
                distances, neighbors = self._neighbors(keys, bank, norms, count)
                total.add_(net.combine(logits, mix, distances, self.labels[neighbors]))
            output[start:start + size] = total[:size].argmax(dim=1).cpu().numpy()
        return output
