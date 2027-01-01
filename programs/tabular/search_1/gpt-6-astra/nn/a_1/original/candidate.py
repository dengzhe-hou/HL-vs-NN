import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _Network(nn.Module):
    def __init__(self, n_features, knots, scale, width=192):
        super().__init__()
        self.register_buffer("knots", knots.clone())
        self.frequency = nn.Parameter(torch.randn(10, 12) * scale)
        self.spline_weight = nn.Parameter(
            torch.randn(10, knots.shape[1] + 1, 12) * 0.08
        )
        self.input = nn.Linear(n_features + 240 + 120, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 2),
                nn.GELU(),
                nn.Dropout(0.06),
                nn.Linear(width * 2, width),
            )
            for _ in range(3)
        ])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 7)

    def forward(self, x):
        numeric = x[:, :10]
        phase = numeric.unsqueeze(-1) * self.frequency * (2.0 * math.pi)
        hinges = torch.relu(numeric.unsqueeze(-1) - self.knots)
        basis = torch.cat((numeric.unsqueeze(-1), hinges), dim=-1)
        spline = (
            basis.unsqueeze(-1) * self.spline_weight.unsqueeze(0)
        ).sum(dim=2)
        z = torch.cat(
            (x, phase.sin().flatten(1), phase.cos().flatten(1),
             spline.flatten(1)),
            dim=1,
        )
        z = self.input(z)
        for block in self.blocks:
            z = z + 0.5 * block(z)
        return self.output(self.norm(z))


class Classifier:
    def __init__(self):
        self.models = []

    def _raw_extra(self, a):
        aspect = a[:, 1:2] * np.float32(math.pi / 180.0)
        slope = a[:, 2:3] * np.float32(math.pi / 180.0)
        horizontal = a[:, 3:4]
        vertical = a[:, 4:5]
        return np.concatenate(
            (
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
                np.log1p(np.maximum(horizontal, 0.0)),
                np.sign(vertical) * np.log1p(np.abs(vertical)),
                np.log1p(np.maximum(a[:, 5:6], 0.0)),
                np.log1p(np.maximum(a[:, 9:10], 0.0)),
                np.hypot(horizontal, vertical),
                a[:, 0:1] - vertical,
                np.arctan2(vertical, horizontal + np.float32(1.0)),
                a[:, 6:7] - a[:, 8:9],
                a[:, 7:8] - (a[:, 6:7] + a[:, 8:9]) * 0.5,
            ),
            axis=1,
        ).astype(np.float32, copy=False)

    def _features(self, X):
        a = np.asarray(X, dtype=np.float32)
        numeric = np.clip((a[:, :10] - self.mean) / self.std, -12.0, 12.0)
        extra = np.clip(
            (self._raw_extra(a) - self.extra_mean) / self.extra_std,
            -12.0, 12.0,
        )
        return np.ascontiguousarray(
            np.concatenate((numeric, a[:, 10:54], extra), axis=1),
            dtype=np.float32,
        )

    @staticmethod
    def _copy_state(model):
        return {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }

    @staticmethod
    def _lr(epoch):
        warmup = min(1.0, (epoch + 1) / 8.0)
        return warmup * max(0.00012, 0.0014 * (0.995 ** epoch))

    def _train(self, x, y, knots, seed, scale, epochs, deadline,
               validation=None, tail=0):
        torch.manual_seed(seed)
        model = _Network(x.shape[1], knots, scale).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0014, weight_decay=0.012
        )
        best_score = -float("inf")
        best_state = None
        best_epoch = 0
        completed = 0
        average_state = None
        average_count = 0
        duration = 0.0
        expired = False

        for epoch in range(epochs):
            now = time.monotonic()
            if now + max(0.5, duration * 1.15) >= deadline:
                break
            epoch_started = now
            model.train()
            lr = self._lr(epoch)
            if tail and epoch >= epochs - tail:
                progress = (epoch - (epochs - tail) + 1) / tail
                lr *= 0.08 + 0.92 * 0.5 * (
                    1.0 + math.cos(math.pi * progress)
                )
            for group in optimizer.param_groups:
                group["lr"] = lr

            order = torch.randperm(len(y), device=self.device)
            for batch_number, indices in enumerate(order.split(256)):
                if batch_number % 16 == 0 and time.monotonic() >= deadline - 0.5:
                    expired = True
                    break
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(logits, y[indices])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            if expired:
                break
            completed = epoch + 1
            model.eval()

            if validation is not None:
                vx, vy = validation
                with torch.inference_mode():
                    losses = torch.zeros((), device=self.device)
                    correct = torch.zeros((), device=self.device)
                    for start in range(0, len(vy), 1024):
                        target = vy[start:start + 1024]
                        logits = model(vx[start:start + 1024])
                        losses += nn.functional.cross_entropy(
                            logits, target, reduction="sum"
                        )
                        correct += (logits.argmax(1) == target).sum()
                    accuracy = float(correct.item()) / len(vy)
                    logloss = float(losses.item()) / len(vy)
                score = accuracy - 0.025 * logloss
                if score > best_score + 0.00002:
                    best_score = score
                    best_state = self._copy_state(model)
                    best_epoch = completed
                if completed >= 140 and completed - best_epoch >= 100:
                    break
            elif tail and completed > epochs - min(12, tail):
                state = self._copy_state(model)
                average_count += 1
                if average_state is None:
                    average_state = state
                else:
                    for name in average_state:
                        average_state[name].lerp_(
                            state[name], 1.0 / average_count
                        )

            if self.device == "cuda":
                torch.cuda.synchronize()
            duration = time.monotonic() - epoch_started

        if best_state is not None:
            model.load_state_dict(best_state)
        elif average_state is not None:
            model.load_state_dict(average_state)

        model = model.cpu().eval()
        model.requires_grad_(False)
        return model, best_epoch or completed, best_score, completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        seed = int(seed)
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            total = torch.cuda.get_device_properties(0).total_memory
            cap = min(40 * 1024 ** 3, total - 4 * 1024 ** 3)
            torch.cuda.set_per_process_memory_fraction(cap / total, 0)

        a = np.asarray(X_train, dtype=np.float32)
        labels = np.asarray(y_train, dtype=np.int64)
        self.classes_ = np.arange(7, dtype=np.int64)
        self.mean = a[:, :10].mean(0, dtype=np.float64).astype(np.float32)
        self.std = np.maximum(
            a[:, :10].std(0, dtype=np.float64).astype(np.float32), 1e-5
        )
        extra = self._raw_extra(a)
        self.extra_mean = extra.mean(0, dtype=np.float64).astype(np.float32)
        self.extra_std = np.maximum(
            extra.std(0, dtype=np.float64).astype(np.float32), 1e-5
        )
        features = self._features(a)
        indices = np.arange(len(labels))
        counts = np.bincount(labels, minlength=7)
        stratify = labels if counts[counts > 0].min() >= 2 else None
        train_indices, valid_indices = train_test_split(
            indices, test_size=0.16, random_state=seed + 913,
            stratify=stratify,
        )

        quantiles = np.linspace(0.02, 0.98, 24)
        pilot_knots = np.quantile(
            features[train_indices, :10], quantiles, axis=0
        ).T.astype(np.float32)
        full_knots = np.quantile(
            features[:, :10], quantiles, axis=0
        ).T.astype(np.float32)

        x = torch.as_tensor(features, device=self.device)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        ti = torch.as_tensor(train_indices, device=self.device)
        vi = torch.as_tensor(valid_indices, device=self.device)
        tx, ty, vx, vy = x[ti], y[ti], x[vi], y[vi]
        pk = torch.as_tensor(pilot_knots, device=self.device)
        fk = torch.as_tensor(full_knots, device=self.device)

        pilots = []
        scales = (0.35, 0.9)
        pilot_budget = 1350.0 if self.device == "cuda" else 1100.0
        for member, scale in enumerate(scales):
            remaining_pilot = started + pilot_budget - time.monotonic()
            if remaining_pilot <= 5.0:
                break
            stop = min(
                deadline - 120.0,
                time.monotonic() + remaining_pilot / (len(scales) - member),
            )
            model, best_epoch, score, completed = self._train(
                tx, ty, pk, seed + 101 + member * 1009, scale,
                520, stop, validation=(vx, vy),
            )
            if completed:
                pilots.append((score, best_epoch, scale, model))
            if self.device == "cpu":
                break

        del tx, ty, vx, vy, ti, vi, pk
        pilots.sort(key=lambda item: item[0], reverse=True)
        if pilots:
            primary = pilots[0]
            secondary = pilots[1] if len(pilots) > 1 else primary
            configurations = [
                (primary[2], primary[1]),
                (secondary[2], secondary[1]),
                (primary[2], primary[1]),
                (secondary[2], secondary[1]),
            ]
        else:
            configurations = [(0.35, 180), (0.9, 180)]

        self.models = []
        for member, (scale, selected_epochs) in enumerate(configurations):
            remaining = deadline - time.monotonic()
            if remaining < 5.0:
                break
            members_left = len(configurations) - member
            if self.device == "cpu":
                members_left = 1
            stop = min(deadline, time.monotonic() + remaining / members_left)
            base_epochs = max(90, min(540, int(selected_epochs * 1.08)))
            model, _, _, completed = self._train(
                x, y, fk, seed + 10007 + member * 7919,
                scale, base_epochs + 30, stop, tail=30,
            )
            if completed >= 20:
                self.models.append(model)
            if self.device == "cpu":
                break

        if not self.models:
            if not pilots:
                raise RuntimeError("Training time expired before a model completed.")
            self.models = [pilots[0][3]]

        del pilots, x, y, fk
        return self

    @torch.inference_mode()
    def predict(self, X):
        features = self._features(X)
        x = torch.from_numpy(features)
        result = np.empty(len(features), dtype=np.int64)
        for index in range(len(features)):
            row = x[index:index + 1]
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            result[index] = probabilities.argmax(dim=1).item()
        return result
