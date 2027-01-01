import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x):
        self.device = x.device
        a = self._numeric(x)
        self.mean = a.mean(0)
        self.std = a.std(0, unbiased=False).clamp_min(1e-5)
        z = ((a - self.mean) / self.std).clamp(-5, 5)

        q = torch.linspace(0.005, 0.995, 33, device=x.device)
        cuts = torch.quantile(z, q, dim=0).T.contiguous()
        linear = (
            cuts[:, :1]
            + (cuts[:, -1:] - cuts[:, :1])
            * torch.linspace(0, 1, 33, device=x.device)[None, :]
        )
        cuts = 0.85 * cuts + 0.15 * linear
        self.left = cuts[:, :-1].contiguous()
        self.inv_width = (cuts[:, 1:] - cuts[:, :-1]).clamp_min(0.015).reciprocal()

        p = self._piecewise(z)
        self.pmean = p.mean(0)
        self.pscale = (
            (p - self.pmean).square().mean((0, 2), keepdim=False)
            .sqrt().clamp_min(0.12)
        )

        c = self._categorical(x)
        self.cmean = c.mean(0)
        self.cscale = c.std(0, unbiased=False).clamp_min(0.16)
        self.n_num = a.shape[1]
        self.n_cat = c.shape[1]

    def _numeric(self, x):
        e, a, s, h, v, r, m, n, t, f = x[:, :10].unbind(1)
        ar = a * (math.pi / 180.0)
        sr = s * (math.pi / 180.0)
        ca, sa = torch.cos(ar), torch.sin(ar)
        ss = torch.sin(sr)
        d = torch.sqrt(h.square() + v.square() + 1.0)
        return torch.stack((
            e, a, s, h, v, r, m, n, t, f,
            e - v, e + v, e - 0.5 * v,
            d, torch.log1p(h), torch.asinh(v / 20.0),
            r + f, r - f, r + h, r - h,
            f + h, f - h, r + f + h,
            torch.minimum(r, f), torch.maximum(r, f),
            ca, sa, ss * ca, ss * sa,
            (m + n + t) / 3.0, m - t, n - m, n - t,
            v / (h + 35.0),
        ), dim=1)

    def _categorical(self, x):
        soil = x[:, 14:54]
        groups = torch.stack((
            soil[:, :6].sum(1),
            soil[:, 6:8].sum(1),
            soil[:, 8:13].sum(1),
            soil[:, 13:15].sum(1),
            soil[:, 15:18].sum(1),
            soil[:, 18:23].sum(1),
            soil[:, 23:34].sum(1),
            soil[:, 34:40].sum(1),
        ), dim=1)
        return torch.cat((x[:, 10:54], groups), dim=1)

    def _piecewise(self, z):
        return ((z.unsqueeze(-1) - self.left) * self.inv_width).clamp_(0, 1)

    def transform(self, x):
        z = ((self._numeric(x) - self.mean) / self.std).clamp(-5, 5)
        c = (self._categorical(x) - self.cmean) / self.cscale
        p = (self._piecewise(z) - self.pmean) / self.pscale[None, :, None]
        return z.contiguous(), c.contiguous(), p.contiguous()

    def spatial(self, x, variant):
        e, a, s, h, v, r, m, n, t, f = x[:, :10].unbind(1)
        ar = a * (math.pi / 180.0)
        ca = torch.cos(ar)
        sa = torch.sin(ar)
        soil = x[:, 14:54]
        wild = x[:, 10:14]

        if variant == 0:
            u = torch.stack((
                (e - 2700.0) / 65.0,
                (r - 2000.0) / 200.0,
                (f - 1800.0) / 200.0,
                h / 125.0, v / 45.0,
                s / 17.0, ca * 0.65, sa * 0.65,
                (m - 200.0) / 85.0,
                (n - 220.0) / 85.0,
                (t - 140.0) / 85.0,
            ), dim=1)
            return torch.cat((u, soil * 1.2, wild * 5.0), dim=1)

        if variant == 1:
            u = torch.stack((
                (e - 2700.0) / 40.0,
                (r - 2000.0) / 350.0,
                (f - 1800.0) / 350.0,
                h / 140.0, v / 50.0,
                s / 12.0, ca, sa,
                (m - 200.0) / 65.0,
                (n - 220.0) / 65.0,
                (t - 140.0) / 65.0,
            ), dim=1)
            return torch.cat((u, soil * 2.0, wild * 6.0), dim=1)

        if variant == 2:
            u = torch.stack((
                (e - 2700.0) / 95.0,
                (r - 2000.0) / 120.0,
                (f - 1800.0) / 120.0,
                h / 100.0, v / 65.0,
                s / 22.0, ca * 0.4, sa * 0.4,
            ), dim=1)
            return torch.cat((u, soil * 0.65, wild * 5.0), dim=1)

        u = torch.stack((
            (e - 2700.0) / 55.0,
            (e - v - 2700.0) / 80.0,
            (r - 2000.0) / 500.0,
            (f - 1800.0) / 500.0,
            h / 95.0, v / 32.0,
            s / 10.0, ca * 1.1, sa * 1.1,
            (m - 200.0) / 55.0,
            (n - 220.0) / 55.0,
            (t - 140.0) / 55.0,
        ), dim=1)
        return torch.cat((u, soil * 2.7, wild * 7.0), dim=1)


def _squared_distances(q, k, knorm=None):
    if knorm is None:
        knorm = k.square().sum(1)
    return torch.addmm(
        q.square().sum(1, keepdim=True) + knorm.unsqueeze(0),
        q, k.T, beta=1.0, alpha=-2.0,
    ).clamp_min_(0.0)


class _Neighborhood:
    def __init__(self, features, x, y, n_classes):
        self.features = features
        self.labels = F.one_hot(y, n_classes).float()
        self.bank = []
        for i in range(4):
            a = features.spatial(x, i).contiguous()
            self.bank.append((a, a.square().sum(1)))
        self.width = 4 * (3 * n_classes + 4)

    @torch.no_grad()
    def transform(self, x, exclude=None, chunk=512):
        outputs = []
        for start in range(0, len(x), chunk):
            xb = x[start:start + chunk]
            result = []
            for j, (bank, norm) in enumerate(self.bank):
                q = self.features.spatial(xb, j)
                d = _squared_distances(q, bank, norm)
                if exclude is not None:
                    ids = exclude[start:start + len(xb)]
                    d.scatter_(1, ids[:, None], float("inf"))
                dist, idx = d.topk(64, dim=1, largest=False, sorted=True)
                dist = (dist + 1e-5).sqrt()
                lab = self.labels[idx]
                for k, power in ((4, 1.2), (16, 1.7), (64, 2.0)):
                    w = (dist[:, :k] + 0.15).pow(-power)
                    w = w / w.sum(1, keepdim=True)
                    p = (lab[:, :k] * w.unsqueeze(2)).sum(1)
                    result.append((p - 1.0 / self.labels.shape[1]) * 3.0)
                result.append(torch.stack((
                    torch.log1p(dist[:, 0]),
                    torch.log1p(dist[:, 7]),
                    torch.log1p(dist[:, 31]),
                    dist[:, 0] / (dist[:, 15] + 0.01),
                ), dim=1))
            outputs.append(torch.cat(result, dim=1))
        return torch.cat(outputs, dim=0)


class _EnsembleLinear(nn.Module):
    def __init__(self, n_in, n_out, members, groups=None, first=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_out, n_in))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if first:
            if groups is None:
                alpha = torch.empty(members, n_in).bernoulli_(0.5).mul_(2).sub_(1)
            else:
                signs = torch.empty(members, len(groups)).bernoulli_(0.5).mul_(2).sub_(1)
                alpha = torch.repeat_interleave(
                    signs, torch.tensor(groups, dtype=torch.long), dim=1
                )
        else:
            alpha = torch.ones(members, n_in)
        self.alpha = nn.Parameter(alpha)
        self.gamma = nn.Parameter(torch.ones(members, n_out))
        self.bias = nn.Parameter(torch.empty(members, n_out))
        nn.init.uniform_(self.bias, -1.0 / math.sqrt(n_in), 1.0 / math.sqrt(n_in))

    def forward(self, x):
        return F.linear(x * self.alpha, self.weight) * self.gamma + self.bias


class _EnsembleBlock(nn.Module):
    def __init__(self, d_in, d_out, members, dropout, groups=None, first=False):
        super().__init__()
        self.linear = _EnsembleLinear(d_in, d_out, members, groups, first)
        self.bn = nn.BatchNorm1d(d_out, momentum=0.05)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.linear(x)
        shape = x.shape
        x = self.bn(x.reshape(-1, shape[-1])).reshape(shape)
        return self.drop(F.relu(x))


class _TabEnsemble(nn.Module):
    def __init__(self, n_num, n_cat, n_classes, kind, local_width=0,
                 members=8, width=256, depth=3, dropout=0.18, freq_scale=0.7):
        super().__init__()
        self.kind = kind
        self.members = members
        self.local_width = local_width

        if kind == "periodic":
            self.freq = nn.Parameter(torch.randn(n_num, 12) * freq_scale)
            self.phase = nn.Parameter(torch.zeros(n_num, 12))
            d_per = 25
        elif kind == "piecewise":
            d_per = 33
        else:
            d_per = 1

        groups = [d_per] * n_num + [1] * n_cat
        if local_width:
            groups += [1] * local_width

        blocks = [
            _EnsembleBlock(
                sum(groups), width, members, dropout,
                groups=groups, first=True,
            )
        ]
        for _ in range(depth - 1):
            blocks.append(_EnsembleBlock(width, width, members, dropout))
        self.blocks = nn.ModuleList(blocks)
        self.head_weight = nn.Parameter(torch.empty(members, width, n_classes))
        self.head_bias = nn.Parameter(torch.zeros(members, n_classes))
        nn.init.normal_(self.head_weight, std=1.0 / math.sqrt(width))

    def forward(self, z, c, p, local=None):
        if self.kind == "periodic":
            a = z.unsqueeze(-1) * (2.0 * math.pi * self.freq) + self.phase
            a = torch.cat((
                z.unsqueeze(-1) * 2.0, torch.cos(a), torch.sin(a)
            ), dim=2).flatten(1)
            c = c * 2.0
        elif self.kind == "piecewise":
            a = torch.cat((z.unsqueeze(-1) * 2.0, p), dim=2).flatten(1)
            c = c * 2.5
        else:
            a = z

        if self.local_width:
            a = torch.cat((a, c, local * (2.0 if self.kind != "plain" else 1.0)), dim=1)
        else:
            a = torch.cat((a, c), dim=1)

        a = a.unsqueeze(1)
        for block in self.blocks:
            a = block(a)
        logits = torch.bmm(a.transpose(0, 1), self.head_weight)
        return (logits + self.head_bias[:, None, :]).transpose(0, 1)


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(self.norm(x))
        h = self.drop(F.silu(h))
        return x + self.drop(self.fc2(h))


class _RetrievalNet(nn.Module):
    def __init__(self, n_num, n_cat, n_classes, mode, width=160,
                 key_width=96, context_size=48, dropout=0.2, prior=0.0):
        super().__init__()
        self.mode = mode
        self.context_size = context_size
        self.prior = prior
        if mode == "piecewise":
            self.proj = nn.Parameter(torch.randn(n_num, 32, 8) / math.sqrt(32))
            self.proj_bias = nn.Parameter(torch.zeros(n_num, 8))
            n_in = n_num * 9 + n_cat
        elif mode == "periodic":
            self.freq = nn.Parameter(torch.randn(n_num, 6) * 0.5)
            n_in = n_num * 13 + n_cat
        else:
            n_in = n_num + n_cat

        self.encoder = nn.Linear(n_in, width)
        self.key_norm = nn.LayerNorm(width)
        self.key = nn.Linear(width, key_width, bias=False)
        self.label_embedding = nn.Embedding(n_classes, width)
        nn.init.normal_(self.label_embedding.weight, std=0.45)
        self.delta = nn.Sequential(
            nn.Linear(key_width, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )
        self.context_dropout = nn.Dropout(0.25)
        self.context_mix = nn.Linear(width, width)
        self.blocks = nn.ModuleList([
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
        ])
        self.final = nn.Sequential(
            nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, n_classes)
        )
        self.log_scale = nn.Parameter(torch.tensor(-1.5))

    def encode(self, z, c, p):
        if self.mode == "piecewise":
            h = torch.einsum("bni,nio->bno", p, self.proj)
            h = F.relu(h + self.proj_bias)
            inp = torch.cat((z, h.flatten(1), c * 1.5), dim=1)
        elif self.mode == "periodic":
            a = z.unsqueeze(-1) * (2.0 * math.pi * self.freq)
            inp = torch.cat((
                z * 2.0, torch.sin(a).flatten(1),
                torch.cos(a).flatten(1), c * 1.5,
            ), dim=1)
        else:
            inp = torch.cat((z, c), dim=1)
        h = self.encoder(inp)
        key = self.key(self.key_norm(h))
        return h, key

    def retrieve(self, h, q, bank_key, bank_y, q_spatial=None,
                 bank_spatial=None, exclude=None):
        with torch.no_grad():
            d = _squared_distances(q.detach(), bank_key.detach())
            if self.prior > 0.0:
                d.add_(_squared_distances(q_spatial, bank_spatial), alpha=self.prior)
            if exclude is not None:
                d.scatter_(1, exclude[:, None], float("inf"))
            idx = d.topk(self.context_size, dim=1, largest=False, sorted=True).indices

        delta = q.unsqueeze(1) - bank_key[idx]
        dist = delta.square().sum(2)
        if self.prior > 0.0:
            sp = q_spatial.unsqueeze(1) - bank_spatial[idx]
            dist = dist + self.prior * sp.square().sum(2)
        weights = F.softmax(-dist * self.log_scale.clamp(-4.0, 1.0).exp(), dim=1)
        weights = self.context_dropout(weights)
        values = self.label_embedding(bank_y[idx]) + self.delta(delta)
        context = (weights.unsqueeze(2) * values).sum(1)
        h = h + self.context_mix(context)
        for block in self.blocks:
            h = block(h)
        return self.final(h)


class _Data:
    def __init__(self, x, y, n_classes, build_local=True):
        self.x = x
        self.y = y
        self.features = _Features(x)
        self.z, self.c, self.p = self.features.transform(x)
        self.spatial = self.features.spatial(x, 0)
        self.n_classes = n_classes
        self.local = None
        self.neighborhood = None
        self.local_mean = None
        self.local_std = None

        if build_local:
            self.neighborhood = _Neighborhood(self.features, x, y, n_classes)
            local = self.neighborhood.transform(
                x, torch.arange(len(x), device=x.device)
            )
            self.local_mean = local.mean(0)
            self.local_std = local.std(0, unbiased=False).clamp_min(0.2)
            self.local = ((local - self.local_mean) / self.local_std).clamp(-5, 5)

    def query(self, x, with_local=True):
        z, c, p = self.features.transform(x)
        sp = self.features.spatial(x, 0)
        local = None
        if with_local and self.neighborhood is not None:
            local = self.neighborhood.transform(x)
            local = ((local - self.local_mean) / self.local_std).clamp(-5, 5)
        return z, c, p, local, sp


def _make_optimizer(model, lr, weight_decay, cuda):
    decay = []
    no_decay = []
    for name, par in model.named_parameters():
        if par.ndim < 2 or any(
            term in name for term in ("freq", "phase", "alpha", "gamma", "bias")
        ):
            no_decay.append(par)
        else:
            decay.append(par)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr, betas=(0.9, 0.99), eps=1e-8, fused=cuda,
    )


def _learning_rate(epoch, total, base):
    if epoch < 4:
        return base * (0.35 + 0.65 * (epoch + 1) / 4.0)
    progress = (epoch - 4) / max(total - 5, 1)
    return base * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress)))


class Classifier:
    def __init__(self):
        self.models = []

    def _create_model(self, cfg, data):
        f = data.features
        if cfg["type"] == "retrieval":
            model = _RetrievalNet(
                f.n_num, f.n_cat, self.n_classes,
                cfg["kind"], width=cfg["width"],
                key_width=cfg["key_width"],
                context_size=cfg["context"],
                dropout=cfg["dropout"], prior=cfg["prior"],
            )
        else:
            local_width = data.local.shape[1] if cfg["local"] else 0
            model = _TabEnsemble(
                f.n_num, f.n_cat, self.n_classes, cfg["kind"],
                local_width=local_width, members=cfg["members"],
                width=cfg["width"], depth=cfg["depth"],
                dropout=cfg["dropout"], freq_scale=cfg.get("freq", 0.7),
            )
        return model.to(self.device)

    @torch.no_grad()
    def _bank_keys(self, model, data):
        return model.encode(data.z, data.c, data.p)[1].contiguous()

    @torch.no_grad()
    def _predict_model(self, model, cfg, query, data, keys=None):
        z, c, p, local, spatial = query
        if cfg["type"] == "retrieval":
            h, q = model.encode(z, c, p)
            logits = model.retrieve(
                h, q, keys, data.y, spatial, data.spatial,
            )
            return F.softmax(logits / cfg.get("temperature", 1.0), dim=-1)
        logits = model(z, c, p, local)
        return F.softmax(logits / cfg.get("temperature", 1.0), dim=-1).mean(1)

    @torch.no_grad()
    def _validation_prediction(self, model, cfg, data, query):
        model.eval()
        keys = self._bank_keys(model, data) if cfg["type"] == "retrieval" else None
        result = []
        for start in range(0, len(query[0]), 256):
            batch = tuple(
                a[start:start + 256] if a is not None else None for a in query
            )
            result.append(self._predict_model(model, cfg, batch, data, keys))
        return torch.cat(result, dim=0)

    def _train(self, cfg, data, seed, stop_epoch=None, val_query=None,
               checkpoints=None, deadline=None):
        torch.manual_seed(int(seed))
        model = self._create_model(cfg, data)
        optimizer = _make_optimizer(
            model, cfg["lr"], cfg["wd"], self.device.type == "cuda"
        )
        batch_size = cfg["batch"]
        n = len(data.y)
        total = cfg["epochs"]
        end = total if stop_epoch is None else stop_epoch
        predictions = []
        retrieval = cfg["type"] == "retrieval"
        smoothing = cfg.get("smooth", 0.0)

        for epoch in range(end):
            model.train()
            lr = _learning_rate(epoch, total, cfg["lr"])
            for group in optimizer.param_groups:
                group["lr"] = lr

            order = torch.randperm(n, device=self.device)
            for idx in order.split(batch_size):
                if len(idx) < 8:
                    continue
                optimizer.zero_grad(set_to_none=True)
                target = data.y[idx]

                if retrieval:
                    h, q = model.encode(data.z[idx], data.c[idx], data.p[idx])
                    with torch.no_grad():
                        _, bank_key = model.encode(data.z, data.c, data.p)
                        d = _squared_distances(q.detach(), bank_key)
                        if model.prior > 0.0:
                            d.add_(
                                _squared_distances(data.spatial[idx], data.spatial),
                                alpha=model.prior,
                            )
                        d.scatter_(1, idx[:, None], float("inf"))
                        neighbors = d.topk(
                            model.context_size, dim=1, largest=False, sorted=True
                        ).indices

                    flat = neighbors.flatten()
                    _, selected = model.encode(
                        data.z[flat], data.c[flat], data.p[flat]
                    )
                    selected = selected.reshape(len(idx), model.context_size, -1)
                    delta = q[:, None, :] - selected
                    dist = delta.square().sum(2)
                    if model.prior > 0.0:
                        sp = data.spatial[idx, None, :] - data.spatial[neighbors]
                        dist = dist + model.prior * sp.square().sum(2)
                    scale = model.log_scale.clamp(-4.0, 1.0).exp()
                    attn = model.context_dropout(F.softmax(-dist * scale, dim=1))
                    values = model.label_embedding(data.y[neighbors]) + model.delta(delta)
                    context = (attn.unsqueeze(2) * values).sum(1)
                    h = h + model.context_mix(context)
                    for block in model.blocks:
                        h = block(h)
                    logits = model.final(h)
                    loss = F.cross_entropy(logits, target, label_smoothing=smoothing)
                else:
                    local = data.local[idx] if cfg["local"] else None
                    logits = model(data.z[idx], data.c[idx], data.p[idx], local)
                    labels = target[:, None].expand(-1, model.members).reshape(-1)
                    loss = F.cross_entropy(
                        logits.flatten(0, 1), labels, label_smoothing=smoothing
                    )

                loss.backward()
                if retrieval:
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

            if checkpoints is not None and epoch + 1 in checkpoints:
                predictions.append(
                    self._validation_prediction(model, cfg, data, val_query)
                )

            if deadline is not None and (epoch + 1) % 5 == 0:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() > deadline:
                    return None, None

        model.eval()
        for par in model.parameters():
            par.requires_grad_(False)
        return model, predictions

    def _configs(self):
        return [
            dict(
                type="ensemble", kind="piecewise", local=False,
                members=8, width=256, depth=3, dropout=0.17,
                lr=0.003, wd=0.012, batch=256, epochs=88,
                smooth=0.004, temperature=1.0,
            ),
            dict(
                type="ensemble", kind="periodic", local=False,
                members=8, width=256, depth=3, dropout=0.20,
                freq=0.65, lr=0.0025, wd=0.01, batch=256, epochs=88,
                smooth=0.004, temperature=1.0,
            ),
            dict(
                type="retrieval", kind="plain", width=160, key_width=96,
                context=48, dropout=0.20, prior=0.20,
                lr=0.002, wd=0.01, batch=256, epochs=72,
                smooth=0.006, temperature=1.08,
            ),
            dict(
                type="ensemble", kind="piecewise", local=True,
                members=8, width=256, depth=3, dropout=0.21,
                lr=0.0025, wd=0.015, batch=256, epochs=76,
                smooth=0.005, temperature=1.04,
            ),
            dict(
                type="retrieval", kind="piecewise", width=160, key_width=96,
                context=48, dropout=0.22, prior=0.06,
                lr=0.0018, wd=0.012, batch=256, epochs=72,
                smooth=0.005, temperature=1.08,
            ),
            dict(
                type="ensemble", kind="periodic", local=True,
                members=8, width=256, depth=3, dropout=0.22,
                freq=1.15, lr=0.0022, wd=0.015, batch=256, epochs=80,
                smooth=0.005, temperature=1.03,
            ),
            dict(
                type="retrieval", kind="plain", width=192, key_width=128,
                context=64, dropout=0.18, prior=0.0,
                lr=0.0018, wd=0.008, batch=256, epochs=80,
                smooth=0.003, temperature=1.10,
            ),
            dict(
                type="ensemble", kind="plain", local=True,
                members=12, width=256, depth=3, dropout=0.22,
                lr=0.003, wd=0.015, batch=256, epochs=84,
                smooth=0.006, temperature=1.05,
            ),
        ]

    def _split(self, y, seed, fraction=0.195):
        rng = np.random.default_rng(seed)
        train_parts = []
        val_parts = []
        for k in range(self.n_classes):
            ids = np.flatnonzero(y == k)
            rng.shuffle(ids)
            size = max(1, int(round(len(ids) * fraction)))
            val_parts.append(ids[:size])
            train_parts.append(ids[size:])
        tr = np.concatenate(train_parts)
        va = np.concatenate(val_parts)
        rng.shuffle(tr)
        rng.shuffle(va)
        return (
            torch.as_tensor(tr, device=self.device, dtype=torch.long),
            torch.as_tensor(va, device=self.device, dtype=torch.long),
        )

    def _optimize_weights(self, predictions, targets):
        p = torch.stack(predictions, dim=0).detach()
        count = len(predictions)
        log_weights = torch.zeros(count, device=self.device, requires_grad=True)
        optimizer = torch.optim.Adam([log_weights], lr=0.07)
        target_onehot = F.one_hot(targets, self.n_classes).float()
        rows = torch.arange(len(targets), device=self.device)

        for _ in range(220):
            optimizer.zero_grad(set_to_none=True)
            weights = F.softmax(log_weights, dim=0)
            mixture = (weights[:, None, None] * p).sum(0)
            correct = mixture[rows, targets].clamp_min(1e-7)
            nll = -correct.log().mean()
            brier = (mixture - target_onehot).square().sum(1).mean()
            competitors = mixture.masked_fill(target_onehot.bool(), -1.0).max(1).values
            margin_loss = F.softplus((competitors - correct) * 12.0).mean() / 12.0
            entropy_penalty = (weights * (weights.clamp_min(1e-9) * count).log()).sum()
            loss = nll + 0.35 * brier + 0.32 * margin_loss + 0.009 * entropy_penalty
            loss.backward()
            optimizer.step()

        weights = F.softmax(log_weights.detach(), dim=0)
        weights = 0.94 * weights + 0.06 / count
        return weights.cpu().numpy()

    def fit(self, X_train, y_train, seed):
        start_time = time.monotonic()
        torch.set_num_threads(1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.models = []
        x = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            device=self.device,
        )
        y_np = np.ascontiguousarray(y_train, dtype=np.int64)
        y = torch.as_tensor(y_np, device=self.device, dtype=torch.long)
        self.n_classes = int(y_np.max()) + 1
        configs = self._configs()

        final_deadline = start_time + 4020.0
        validation_deadline = start_time + 1300.0
        if self.device.type == "cpu":
            validation_deadline = start_time + 850.0

        checkpoint_lists = [
            sorted(set((
                int(round(cfg["epochs"] * 0.40)),
                int(round(cfg["epochs"] * 0.65)),
                int(round(cfg["epochs"] * 0.84)),
                cfg["epochs"],
            )))
            for cfg in configs
        ]

        validation_runs = []
        validation_labels = []
        duration = np.zeros(len(configs), dtype=np.float64)
        duration_count = np.zeros(len(configs), dtype=np.int64)
        completed = []

        for fold in range(2):
            if time.monotonic() >= validation_deadline:
                break
            tr, va = self._split(y_np, int(seed) + 1031 + 7919 * fold)
            with torch.no_grad():
                data = _Data(x[tr], y[tr], self.n_classes)
                query = data.query(x[va])

            fold_result = {}
            candidate_ids = list(range(len(configs))) if fold == 0 else completed
            for i in candidate_ids:
                if time.monotonic() >= validation_deadline:
                    break
                cfg = configs[i]
                before = time.monotonic()
                model, pred = self._train(
                    cfg, data, int(seed) + 100003 * (fold + 1) + 997 * i,
                    val_query=query, checkpoints=checkpoint_lists[i],
                    deadline=validation_deadline,
                )
                if model is None:
                    break
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - before
                duration[i] += elapsed
                duration_count[i] += 1
                fold_result[i] = pred
                del model

            if fold == 0:
                completed = sorted(fold_result)
            if completed and all(i in fold_result for i in completed):
                validation_runs.append(fold_result)
                validation_labels.append(y[va])
            del data, query
            if not completed:
                break

        if completed and validation_runs:
            predictions = []
            targets = torch.cat(validation_labels)
            for i in completed:
                for j in range(len(checkpoint_lists[i])):
                    predictions.append(torch.cat([run[i][j] for run in validation_runs]))
            weights = self._optimize_weights(predictions, targets)
            weights = weights.reshape(len(completed), -1)
            family_weights = weights.sum(1)
            epoch_weights = weights / family_weights[:, None]
            del predictions, targets
        else:
            completed = list(range(min(4, len(configs))))
            family_weights = np.full(len(completed), 1.0 / len(completed))
            epoch_weights = np.tile(
                np.array([0.08, 0.22, 0.35, 0.35]), (len(completed), 1)
            )

        del validation_runs, validation_labels

        with torch.no_grad():
            self.data = _Data(x, y, self.n_classes)
        duration = duration / np.maximum(duration_count, 1)
        family_weights = family_weights / family_weights.sum()
        order = np.argsort(-family_weights)
        trained_counts = np.zeros(len(completed), dtype=np.int64)
        retained = [[] for _ in completed]

        target_models = 48 if self.device.type == "cuda" else 12
        desired = np.maximum(
            2, np.rint(target_models * (
                0.70 * family_weights + 0.30 / len(completed)
            )).astype(np.int64)
        )
        desired = np.minimum(desired, 10)
        rng = np.random.default_rng(int(seed) + 8191)

        for round_id in range(int(desired.max())):
            for pos in order:
                pos = int(pos)
                if trained_counts[pos] >= desired[pos]:
                    continue
                i = completed[pos]
                cfg = configs[i]
                remaining = final_deadline - time.monotonic()
                expected = duration[i] * 1.45 if duration[i] > 0 else 35.0
                if self.models or any(retained):
                    if remaining < max(12.0, expected):
                        continue

                count = int(trained_counts[pos])
                probs = epoch_weights[pos].astype(np.float64)
                probs = probs / probs.sum()
                if count == 0:
                    j = int(np.argmax(probs))
                else:
                    u = ((count * 0.6180339887498949) + 0.17) % 1.0
                    j = min(len(probs) - 1, int(np.searchsorted(np.cumsum(probs), u)))
                stop_epoch = checkpoint_lists[i][j]
                fit_seed = int(rng.integers(1, 2147483646))
                before = time.monotonic()
                model, _ = self._train(
                    cfg, self.data, fit_seed, stop_epoch=stop_epoch,
                    deadline=final_deadline if any(retained) else None,
                )
                if model is None:
                    continue
                with torch.no_grad():
                    keys = (
                        self._bank_keys(model, self.data)
                        if cfg["type"] == "retrieval" else None
                    )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - before
                estimate = elapsed * cfg["epochs"] / stop_epoch
                duration[i] = (
                    estimate if duration[i] == 0 else 0.5 * duration[i] + 0.5 * estimate
                )
                retained[pos].append((model, cfg, keys))
                trained_counts[pos] += 1

            if time.monotonic() >= final_deadline - 10.0:
                break

        used_weight = sum(
            float(family_weights[i]) for i in range(len(completed)) if retained[i]
        )
        for pos, family in enumerate(retained):
            if not family:
                continue
            weight = float(family_weights[pos]) / (used_weight * len(family))
            for model, cfg, keys in family:
                self.models.append((model, cfg, keys, weight))

        self.use_local = any(
            cfg.get("local", False) for _, cfg, _, _ in self.models
        )
        self.inference_batch = 64
        self.data.p = None
        self.data.z = None
        self.data.c = None
        self.data.local = None
        return self

    @torch.inference_mode()
    def predict(self, X):
        x_np = np.ascontiguousarray(X, dtype=np.float32)
        n = len(x_np)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device)
        batch_size = self.inference_batch
        answers = []

        for start in range(0, n, batch_size):
            xb = x[start:start + batch_size]
            actual = len(xb)
            if actual < batch_size:
                padded = torch.empty(
                    (batch_size, 54), dtype=torch.float32, device=self.device
                )
                padded[:actual].copy_(xb)
                padded[actual:].copy_(xb[:1].expand(batch_size - actual, -1))
                xb = padded

            query = self.data.query(xb, with_local=self.use_local)
            scores = torch.zeros(
                (batch_size, self.n_classes), dtype=torch.float64, device=self.device
            )
            for model, cfg, keys, weight in self.models:
                probability = self._predict_model(model, cfg, query, self.data, keys)
                scores.add_(probability, alpha=weight)
            answers.append(scores[:actual].argmax(1))

        return torch.cat(answers).cpu().numpy()
