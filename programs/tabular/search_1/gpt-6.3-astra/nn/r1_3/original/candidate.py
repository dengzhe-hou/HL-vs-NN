import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Features:
    def __init__(self, x):
        z = self._numeric(x)
        self.mean = z.mean(0)
        self.std = z.std(0, unbiased=False).clamp_min(1e-5)
        self.knots = {}
        for bins in (16, 32, 64, 96):
            indices = torch.linspace(
                0, len(x) - 1, bins + 1, device=x.device
            ).round().long()
            values = z[:, :16].sort(dim=0).values
            self.knots[bins] = [
                torch.unique_consecutive(values[indices, j]).contiguous()
                for j in range(16)
            ]

    @staticmethod
    def _numeric(x):
        e, a, s, h, v, r, m, n, p, f = x[:, :10].unbind(1)
        angle = a * (math.pi / 180.0)
        slope = s * (math.pi / 180.0)
        sa = torch.sin(angle)
        ca = torch.cos(angle)
        ss = torch.sin(slope)
        hydro = torch.sqrt(h.square() + v.square())
        water = e - v
        return torch.stack(
            (
                e,
                r,
                f,
                water,
                h,
                v,
                s,
                a,
                m,
                n,
                p,
                hydro,
                r + f,
                r - f,
                e + v,
                torch.atan2(v, h + 1.0),
                sa,
                ca,
                sa * ss,
                ca * ss,
                torch.cos(slope),
                torch.log1p(h),
                torch.log1p(r),
                torch.log1p(f),
                torch.sign(v) * torch.log1p(v.abs()),
                torch.log1p(hydro),
                m - p,
                m + p - 2.0 * n,
                (m + n + p) / 3.0,
                torch.maximum(torch.maximum(m, n), p)
                - torch.minimum(torch.minimum(m, n), p),
                r + h,
                r - h,
                f + h,
                f - h,
                torch.minimum(r, f),
                torch.maximum(r, f),
                torch.sqrt(r.square() + f.square()),
                torch.atan2(r, f + 1.0),
                v / (h + 30.0),
                e - 0.5 * v,
                torch.sin(2.0 * angle),
                torch.cos(2.0 * angle),
                torch.sin(3.0 * angle),
                torch.cos(3.0 * angle),
                (h == 0).float(),
                (v == 0).float(),
                (v < 0).float(),
                (p == 0).float(),
            ),
            dim=1,
        )

    def _hats(self, raw, spec):
        parts = []
        for j, bins, scale in spec:
            knots = self.knots[bins][j]
            count = knots.numel()
            if count < 2:
                continue
            value = raw[:, j].contiguous()
            idx = torch.searchsorted(knots, value).clamp_(1, count - 1)
            left = knots[idx - 1]
            right = knots[idx]
            frac = ((value - left) / (right - left)).clamp_(0.0, 1.0)
            out = raw.new_zeros((raw.shape[0], count))
            out.scatter_(1, (idx - 1)[:, None], (1.0 - frac)[:, None])
            out.scatter_(1, idx[:, None], frac[:, None])
            parts.append(out * scale)
        return torch.cat(parts, dim=1)

    def transform(self, x, kind):
        raw = self._numeric(x)
        z = ((raw - self.mean) / self.std).clamp_(-5.0, 5.0)
        wilderness = x[:, 10:14]
        soil = x[:, 14:54]
        if kind in (0, 2, 4):
            numeric = z
        else:
            numeric = torch.cat((z[:, :29], z[:, 44:]), dim=1)

        parts = [
            numeric,
            z[:, :4] * 1.5,
            wilderness * 2.5,
            soil * 4.5,
        ]

        if kind == 0:
            spec = [(j, 64, 4.0) for j in range(4)]
            spec += [(j, 32, 2.5) for j in range(4, 12)]
            spec += [(j, 32, 2.0) for j in range(12, 16)]
            parts.append(self._hats(raw, spec))
        elif kind == 1:
            spec = [(j, 32, 3.0) for j in range(4)]
            spec += [(j, 16, 2.0) for j in (4, 5, 6, 7)]
            parts.append(self._hats(raw, spec))
        elif kind == 2:
            spec = [(j, 96, 5.0) for j in range(4)]
            spec += [(j, 32, 2.0) for j in (4, 5, 6, 7, 11, 12, 13)]
            spec += [(j, 16, 1.8) for j in (8, 9, 10, 14, 15)]
            parts.append(self._hats(raw, spec))
        elif kind == 3:
            spec = [(j, 16, 2.5) for j in range(8)]
            parts.append(self._hats(raw, spec))
        elif kind == 4:
            spec = [(j, 32, 3.5) for j in range(4)]
            spec += [(j, 16, 2.0) for j in range(4, 16)]
            parts.append(self._hats(raw, spec))
        else:
            spec = [(j, 64, 4.0) for j in (0, 1, 2, 3)]
            spec += [(j, 32, 2.5) for j in (4, 5, 6, 7, 11)]
            parts.append(self._hats(raw, spec))

        base = torch.cat(parts, dim=1).contiguous()
        periodic = z[:, :16].contiguous()
        spatial = z[:, :3].contiguous()
        return base, periodic, spatial


class _EnsembleLinear(nn.Module):
    def __init__(self, members, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(members, in_features, out_features)
        )
        bound = math.sqrt(6.0 / in_features)
        nn.init.uniform_(self.weight, -bound, bound)
        if bias:
            self.bias = nn.Parameter(torch.zeros(members, 1, out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        y = torch.bmm(x, self.weight)
        if self.bias is not None:
            y = y + self.bias
        return y


class _EnsembleNorm(nn.Module):
    def __init__(self, members, width):
        super().__init__()
        self.members = members
        self.width = width
        self.norm = nn.BatchNorm1d(
            members * width, eps=1e-5, momentum=0.08
        )

    def forward(self, x):
        m, b, d = x.shape
        if self.training:
            y = x.transpose(0, 1).reshape(b, m * d)
            y = self.norm(y)
            return y.reshape(b, m, d).transpose(0, 1).contiguous()
        mean = self.norm.running_mean.view(m, 1, d)
        var = self.norm.running_var.view(m, 1, d)
        weight = self.norm.weight.view(m, 1, d)
        bias = self.norm.bias.view(m, 1, d)
        return (x - mean) * torch.rsqrt(var + self.norm.eps) * weight + bias


class _Network(nn.Module):
    def __init__(self, members, input_dim, kind):
        super().__init__()
        self.members = members
        self.kind = kind

        configs = (
            (256, 3, 0.24, 0, 0),
            (256, 3, 0.22, 12, 0),
            (320, 3, 0.30, 0, 0),
            (256, 4, 0.20, 16, 0),
            (256, 3, 0.24, 8, 48),
            (320, 3, 0.26, 6, 64),
        )
        width, depth, dropout, frequencies, projections = configs[kind]
        self.dropout = dropout
        self.frequencies = frequencies
        self.projections = projections
        self.residual = kind in (1, 3, 4)
        self.activation = "relu" if kind in (0, 3, 5) else "silu"

        if frequencies:
            high = 3.5 if kind == 1 else 6.0
            if kind in (4, 5):
                high = 2.5
            scales = torch.logspace(
                math.log10(0.06), math.log10(high), frequencies
            )
            freq = torch.randn(members, 1, 16, frequencies)
            freq = freq * scales.view(1, 1, 1, -1)
            freq[:, :, :4, :] *= 1.6
            freq[:, :, 6:11, :] *= 0.65
            self.freq = nn.Parameter(freq)
            input_dim += 32 * frequencies
        else:
            self.register_parameter("freq", None)

        if projections:
            scales = torch.logspace(
                math.log10(0.15), math.log10(5.0), projections
            )
            proj = torch.randn(members, 3, projections)
            proj *= scales.view(1, 1, -1)
            self.proj = nn.Parameter(proj)
            input_dim += 2 * projections
        else:
            self.register_parameter("proj", None)

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(depth):
            self.layers.append(
                _EnsembleLinear(
                    members, input_dim if i == 0 else width, width, bias=False
                )
            )
            self.norms.append(_EnsembleNorm(members, width))

        self.head = _EnsembleLinear(members, width, 7)
        with torch.no_grad():
            self.head.weight.mul_(0.5)

    def forward(self, base, periodic, spatial):
        parts = [base]
        if self.frequencies:
            angle = periodic.unsqueeze(-1) * self.freq * (2.0 * math.pi)
            scale = 0.65 if self.kind == 3 else 0.55
            parts.append(torch.sin(angle).flatten(2) * scale)
            parts.append(torch.cos(angle).flatten(2) * scale)
        if self.projections:
            angle = torch.bmm(spatial, self.proj) * (2.0 * math.pi)
            parts.append(torch.sin(angle) * 0.8)
            parts.append(torch.cos(angle) * 0.8)

        x = torch.cat(parts, dim=2) if len(parts) > 1 else base
        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            y = norm(layer(x))
            if self.activation == "relu":
                y = F.relu(y)
            else:
                y = F.silu(y)
            if self.residual and i > 0:
                y = y + 0.45 * x
            rate = self.dropout * (0.75 if i == 0 else 1.0)
            x = F.dropout(y, p=rate, training=self.training)
        return self.head(x)


class Classifier:
    def __init__(self):
        self.models = []

    @staticmethod
    def _expand(features, members):
        return tuple(
            a.unsqueeze(0).expand(members, -1, -1) for a in features
        )

    @staticmethod
    def _select(features, indices):
        return tuple(a[indices] for a in features)

    @staticmethod
    def _lr(epoch, total, peak):
        warmup = 6
        if epoch < warmup:
            return peak * (0.2 + 0.8 * (epoch + 1) / warmup)
        progress = (epoch - warmup) / max(1, total - warmup - 1)
        return peak * (0.045 + 0.955 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    @torch.no_grad()
    def _validation_logits(self, model, features):
        model.eval()
        outputs = []
        for start in range(0, len(features[0]), 512):
            batch = tuple(a[start:start + 512] for a in features)
            outputs.append(model(*self._expand(batch, model.members)))
        return torch.cat(outputs, dim=1)

    @staticmethod
    def _calibrate(logits, target):
        temperatures = logits.new_tensor(
            [0.75, 0.85, 0.95, 1.05, 1.15, 1.3, 1.45, 1.65, 1.9]
        )
        probs = torch.softmax(
            logits.unsqueeze(0) / temperatures[:, None, None, None], dim=-1
        ).mean(1)
        truth = F.one_hot(target, 7).float()
        nll = -(probs.clamp_min(1e-9).log() * truth[None]).sum(-1).mean(-1)
        brier = (probs - truth[None]).square().sum(-1).mean(-1)
        scores = nll + 0.7 * brier
        best = int(scores.argmin().item())
        return (
            float(scores[best].item()),
            float(temperatures[best].item()),
            probs[best].detach().clone(),
        )

    def _train(
        self,
        features,
        target,
        kind,
        members,
        total_epochs,
        stop_epoch,
        validation=None,
        deadline=None,
    ):
        model = _Network(members, features[0].shape[1], kind).to(self.device)
        special = []
        ordinary = []
        for name, param in model.named_parameters():
            if name in ("freq", "proj"):
                special.append(param)
            else:
                ordinary.append(param)

        peak = (0.0028, 0.0025, 0.0025, 0.0022, 0.0024, 0.0024)[kind]
        groups = [{"params": ordinary, "lr": peak, "weight_decay": 0.015}]
        if special:
            groups.append(
                {"params": special, "lr": peak * 0.35, "weight_decay": 0.0}
            )

        optimizer = torch.optim.AdamW(
            groups,
            betas=(0.9, 0.99),
            eps=1e-8,
            fused=self.device.type == "cuda",
        )

        n = len(target)
        batch_size = 256 if kind in (0, 2, 4) else 192
        steps = max(1, int(round(n / batch_size)))
        checkpoints = {35, 60, 85, 110, 135, 155, total_epochs}
        best = None
        completed = 0

        for epoch in range(stop_epoch):
            model.train()
            lr = self._lr(epoch, total_epochs, peak)
            optimizer.param_groups[0]["lr"] = lr
            if special:
                optimizer.param_groups[1]["lr"] = lr * 0.35

            permutations = torch.rand(
                members, n, device=self.device
            ).argsort(dim=1)

            for idx in torch.tensor_split(permutations, steps, dim=1):
                optimizer.zero_grad(set_to_none=True)
                batch = self._select(features, idx)
                logits = model(*batch)
                labels = target[idx]
                loss = F.cross_entropy(
                    logits.reshape(-1, 7),
                    labels.reshape(-1),
                    reduction="sum",
                ) / idx.shape[1]
                loss.backward()
                optimizer.step()

            completed = epoch + 1
            if validation is not None and completed in checkpoints:
                valid_features, valid_target = validation
                logits = self._validation_logits(model, valid_features)
                score, temp, probs = self._calibrate(logits, valid_target)
                if best is None or score < best[0] + 0.0004:
                    best = (score, completed, temp, probs)

            if completed % 10 == 0 and deadline is not None:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                if time.monotonic() >= deadline:
                    break

        model.eval()
        return model, best, completed

    @staticmethod
    def _blend_weights(predictions, labels):
        if len(predictions) == 1:
            return np.ones(1, dtype=np.float32)
        p = torch.stack(predictions, dim=0).detach()
        y = F.one_hot(labels, 7).float()
        logits = torch.zeros(len(predictions), device=p.device, requires_grad=True)
        optimizer = torch.optim.Adam([logits], lr=0.06)
        for _ in range(160):
            optimizer.zero_grad(set_to_none=True)
            weights = torch.softmax(logits, dim=0)
            mix = (weights[:, None, None] * p).sum(0)
            nll = -(y * mix.clamp_min(1e-9).log()).sum(1).mean()
            brier = (mix - y).square().sum(1).mean()
            regularizer = 0.012 * (weights - 1.0 / len(predictions)).square().sum()
            loss = nll + 0.7 * brier + regularizer
            loss.backward()
            optimizer.step()
        weights = torch.softmax(logits.detach(), dim=0)
        weights = 0.85 * weights + 0.15 / len(predictions)
        return weights.cpu().numpy()

    def fit(self, X_train, y_train, seed):
        start = time.monotonic()
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True

        self.models = []
        x = torch.as_tensor(
            np.ascontiguousarray(X_train, dtype=np.float32),
            device=self.device,
        )
        y = torch.as_tensor(
            np.ascontiguousarray(y_train, dtype=np.int64),
            device=self.device,
        ).reshape(-1)

        train_idx = []
        valid_idx = []
        for c in range(7):
            ids = torch.where(y == c)[0]
            ids = ids[torch.randperm(len(ids), device=self.device)]
            nv = max(1, int(round(len(ids) * 0.16)))
            valid_idx.append(ids[:nv])
            train_idx.append(ids[nv:])
        train_idx = torch.cat(train_idx)
        valid_idx = torch.cat(valid_idx)
        x_train = x[train_idx]
        y_train_t = y[train_idx]
        x_valid = x[valid_idx]
        y_valid = y[valid_idx]

        validation_builder = _Features(x_train)
        self.builder = _Features(x)

        total_epochs = 175
        deadline = start + 4050.0
        configs = (0, 1, 2, 4, 3, 5)
        validation_predictions = []
        run_times = []

        for kind in configs:
            now = time.monotonic()
            if run_times and now + 1.25 * max(run_times) >= deadline:
                break

            run_start = now
            torch.manual_seed(int(seed) + 1009 * (kind + 1))
            tr = validation_builder.transform(x_train, kind)
            va = validation_builder.transform(x_valid, kind)

            validation_members = 6 if self.device.type == "cuda" else 2
            full_members = 10 if self.device.type == "cuda" else 3
            validation_deadline = min(
                deadline - 30.0,
                run_start + 0.42 * (deadline - run_start),
            )

            valid_model, best, completed = self._train(
                tr,
                y_train_t,
                kind,
                validation_members,
                total_epochs,
                total_epochs,
                validation=(va, y_valid),
                deadline=validation_deadline,
            )

            if best is None:
                logits = self._validation_logits(valid_model, va)
                score, temp, val_probs = self._calibrate(logits, y_valid)
                selected_epoch = completed
            else:
                score, selected_epoch, temp, val_probs = best

            del valid_model, tr, va
            torch.manual_seed(int(seed) + 7919 * (kind + 1))
            full_features = self.builder.transform(x, kind)

            model, _, trained_epochs = self._train(
                full_features,
                y,
                kind,
                full_members,
                total_epochs,
                selected_epoch,
                validation=None,
                deadline=deadline,
            )
            del full_features

            if trained_epochs < max(10, int(0.65 * selected_epoch)) and self.models:
                del model
                break

            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.models.append((kind, model, temp))
            validation_predictions.append(val_probs)

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            run_times.append(time.monotonic() - run_start)
            if time.monotonic() >= deadline:
                break

        self.weights = self._blend_weights(validation_predictions, y_valid)
        self.inference_batch = 64
        return self

    @torch.inference_mode()
    def predict(self, X):
        x = torch.as_tensor(
            np.ascontiguousarray(X, dtype=np.float32),
            device=self.device,
        )
        n = len(x)
        if n == 0:
            return np.empty(0, dtype=np.int64)

        batch_size = self.inference_batch
        results = []
        for start in range(0, n, batch_size):
            batch = x[start:start + batch_size]
            size = batch.shape[0]
            if size < batch_size:
                padded = batch.new_zeros((batch_size, 54))
                padded[:size].copy_(batch)
                batch = padded

            probabilities = batch.new_zeros((batch_size, 7))
            for weight, (kind, model, temperature) in zip(
                self.weights, self.models
            ):
                features = self.builder.transform(batch, kind)
                logits = model(*self._expand(features, model.members))
                member_probs = torch.softmax(logits / temperature, dim=-1)
                probabilities.add_(member_probs.mean(0), alpha=float(weight))

            results.append(probabilities[:size].argmax(1))

        return torch.cat(results).cpu().numpy().astype(np.int64, copy=False)
