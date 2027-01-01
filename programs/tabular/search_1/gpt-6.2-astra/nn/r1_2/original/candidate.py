import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _TerrainNet(nn.Module):
    def __init__(self, n_cont, knots, width, dropout):
        super().__init__()
        self.register_buffer("knots", knots)
        self.register_buffer("gaps", (knots[:, 1:] - knots[:, :-1]).clamp_min(0.025))
        self.register_buffer("mean", torch.zeros(n_cont))
        self.register_buffer("scale", torch.ones(n_cont))
        self.n_cont = n_cont
        bins = knots.shape[1] - 1
        self.numeric_weight = nn.Parameter(torch.empty(n_cont, bins, 12))
        nn.init.normal_(self.numeric_weight, std=0.18 / math.sqrt(bins))
        self.input_layer = nn.Linear(n_cont * 13 + 44, width)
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
        self.metric = nn.Linear(width, 32)
        self.raw_weights = nn.Parameter(torch.zeros(12))
        self.metric_scale = nn.Parameter(torch.tensor(0.0))
        self.temperature = nn.Parameter(torch.tensor(-0.4))
        self.classifier = nn.Linear(width, 7)
        self.gate = nn.Linear(width + 2, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -0.4)

    def encode(self, inputs):
        c = inputs[:, :self.n_cont]
        indicators = inputs[:, self.n_cont:]
        z = ((c - self.mean) / self.scale).clamp(-8, 8)
        ramps = ((c.unsqueeze(-1) - self.knots[:, :-1]) / self.gaps).clamp(0, 1)
        numeric = torch.einsum("ndb,dbe->nde", ramps, self.numeric_weight)
        h = self.input_layer(torch.cat((z, numeric.flatten(1), indicators), dim=1))
        for block in self.blocks:
            h = h + block(h)
        h = self.norm(h)
        learned = F.normalize(self.metric(h), dim=1) * (2.5 * self.metric_scale.exp().clamp(0.2, 5))
        raw = torch.cat((z[:, :10], z[:, 10:12]), dim=1)
        raw = raw * (0.38 * self.raw_weights.exp().clamp(0.2, 5))
        key = torch.cat((learned, raw, indicators[:, :4] * 1.3, indicators[:, 4:] * 0.8), dim=1)
        return h, key

    def classify(self, h, key, bank, squared_norm, bank_labels, exclude=None):
        distance = key.square().sum(1, keepdim=True) + squared_norm - 2 * (key @ bank.T)
        if exclude is not None:
            distance.scatter_(1, exclude[:, None], float("inf"))
        d, ids = distance.topk(min(48, bank.shape[0] - 1), largest=False, sorted=True)
        temp = self.temperature.exp().clamp(0.06, 5)
        weights = torch.softmax(-(d - d[:, :1]) / temp, dim=1)
        neighbors = (bank_labels[ids] * weights.unsqueeze(-1)).sum(1)
        evidence = torch.cat((d[:, :1].clamp(0, 20), neighbors.amax(1, keepdim=True)), dim=1)
        gate = torch.sigmoid(self.gate(torch.cat((h, evidence), dim=1)))
        base = self.classifier(h)
        prob = (1 - gate) * base.softmax(1) + gate * neighbors
        return prob, base


class Classifier:
    @staticmethod
    def _inputs(x):
        angle = x[:, 1:2] * (math.pi / 180)
        slope = x[:, 2:3] * (math.pi / 180)
        east, north = angle.sin(), angle.cos()
        hydro = x[:, 3:4]
        vertical = x[:, 4:5]
        cont = torch.cat((
            x[:, :1], east, north, x[:, 2:10],
            (hydro.square() + vertical.square()).sqrt(),
            x[:, :1] - vertical,
            east * slope.sin(), north * slope.sin(),
            torch.atan2(vertical, hydro.clamp_min(1)),
            (x[:, 5:6] - x[:, 9:10]),
        ), dim=1)
        return torch.cat((cont, x[:, 10:]), dim=1)

    @staticmethod
    @torch.no_grad()
    def _bank(net, x):
        net.eval()
        keys = torch.cat([net.encode(block)[1] for block in x.split(512)])
        return keys.contiguous(), keys.square().sum(1).unsqueeze(0)

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(int(seed))
        rng = np.random.default_rng(seed)
        x = self._inputs(torch.as_tensor(np.ascontiguousarray(X_train), device=self.device, dtype=torch.float32))
        labels = np.asarray(y_train, dtype=np.int64)
        y = torch.as_tensor(labels, device=self.device)
        n_cont = x.shape[1] - 44
        self.members = []
        for member in range(6):
            if member and time.monotonic() - start > 3950:
                break
            validation = []
            training = []
            for cls in np.unique(labels):
                indices = rng.permutation(np.flatnonzero(labels == cls))
                boundary = max(1, round(0.055 * len(indices)))
                validation.extend(indices[:boundary])
                training.extend(indices[boundary:])
            tr = torch.as_tensor(rng.permutation(training), device=self.device)
            va = torch.as_tensor(validation, device=self.device)
            xt, yt = x[tr], y[tr]
            bank_labels = F.one_hot(yt, 7).float()
            bins = (24, 40, 32)[member % 3]
            levels = torch.linspace(0, 1, bins + 1, device=self.device)
            knots = torch.quantile(xt[:, :n_cont], levels, dim=0).T.contiguous()
            width = (192, 224, 160)[member % 3]
            net = _TerrainNet(n_cont, knots, width, (0.12, 0.16, 0.10)[member % 3]).to(self.device)
            net.mean.copy_(xt[:, :n_cont].mean(0))
            net.scale.copy_(xt[:, :n_cont].std(0).clamp_min(0.01))
            opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.012)
            best_loss = float("inf")
            best_state = None
            best_epoch = 0
            epochs = 145
            for epoch in range(epochs):
                bank, norm = self._bank(net, xt)
                net.train()
                lr = 0.0013 * min(1, (epoch + 1) / 5) * (0.10 + 0.90 * (1 + math.cos(math.pi * epoch / epochs)) / 2)
                for group in opt.param_groups:
                    group["lr"] = lr
                for ix in torch.randperm(len(yt), device=self.device).split(256):
                    h, key = net.encode(xt[ix])
                    prob, base = net.classify(h, key, bank, norm, bank_labels, ix)
                    loss = F.nll_loss(prob.clamp_min(1e-9).log(), yt[ix])
                    loss = loss + 0.25 * F.cross_entropy(base, yt[ix], label_smoothing=0.035)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                    opt.step()
                if epoch % 3 == 2 or epoch == 0:
                    with torch.no_grad():
                        bank, norm = self._bank(net, xt)
                        predictions = []
                        for ids in va.split(256):
                            h, key = net.encode(x[ids])
                            predictions.append(net.classify(h, key, bank, norm, bank_labels)[0])
                        score = F.nll_loss(torch.cat(predictions).clamp_min(1e-9).log(), y[va]).item()
                    if score < best_loss:
                        best_loss = score
                        best_epoch = epoch
                        best_state = {name: value.detach().clone() for name, value in net.state_dict().items()}
                    if epoch >= 65 and epoch - best_epoch >= 30:
                        break
                if time.monotonic() - start > 4080:
                    break
            if best_state is not None:
                net.load_state_dict(best_state)
            bank, norm = self._bank(net, x)
            self.members.append((net, bank, norm, F.one_hot(y, 7).float()))
        return self

    @torch.inference_mode()
    def predict(self, X):
        result = np.empty(len(X), dtype=np.int64)
        block_size = 32
        for start in range(0, len(X), block_size):
            part = np.ascontiguousarray(X[start:start + block_size], dtype=np.float32)
            raw = torch.zeros((block_size, 54), device=self.device)
            raw[:len(part)].copy_(torch.from_numpy(part))
            inputs = self._inputs(raw)
            total = torch.zeros((block_size, 7), device=self.device)
            for net, bank, norm, labels in self.members:
                h, key = net.encode(inputs)
                prob, _ = net.classify(h, key, bank, norm, labels)
                total.add_(prob)
            result[start:start + len(part)] = total[:len(part)].argmax(1).cpu().numpy()
        return result
