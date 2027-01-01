import math
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.first = nn.Linear(width, width * 2)
        self.second = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.first(self.norm(x))
        z = self.dropout(nn.functional.silu(z))
        return x + 0.5 * self.second(z)


class _Network(nn.Module):
    def __init__(self, dimension, knots, scale, width=192):
        super().__init__()
        self.register_buffer("left", knots[:, :-1].clone())
        self.register_buffer(
            "spacing", (knots[:, 1:] - knots[:, :-1]).clamp_min(0.025)
        )
        self.frequency = nn.Parameter(torch.randn(10, 12) * scale)
        self.spline_weight = nn.Parameter(
            torch.randn(10, knots.shape[1] - 1, 12) * 0.08
        )
        self.spline_bias = nn.Parameter(torch.zeros(10, 12))
        self.input = nn.Linear(dimension + 240 + 120, width)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(width, 0.06) for _ in range(3)]
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 7)

    def forward(self, x):
        numeric = x[:, :10]
        phase = numeric.unsqueeze(-1) * self.frequency * (2.0 * math.pi)
        spline = (
            (numeric.unsqueeze(-1) - self.left) / self.spacing
        ).clamp(0.0, 1.0)
        spline = (
            spline.unsqueeze(-1) * self.spline_weight.unsqueeze(0)
        ).sum(dim=2) + self.spline_bias
        z = torch.cat(
            (
                x,
                phase.sin().flatten(1),
                phase.cos().flatten(1),
                spline.flatten(1),
            ),
            dim=1,
        )
        z = self.input(z)
        for block in self.blocks:
            z = block(z)
        return self.output(self.norm(z))


class Classifier:
    def __init__(self):
        self.models = []

    def _raw_features(self, X):
        a = np.asarray(X, dtype=np.float32)
        aspect = a[:, 1:2] * np.float32(math.pi / 180.0)
        slope = a[:, 2:3] * np.float32(math.pi / 180.0)
        water = a[:, 3:4]
        vertical = a[:, 4:5]
        roads = a[:, 5:6]
        fire = a[:, 9:10]
        extras = np.concatenate(
            (
                np.sin(aspect),
                np.cos(aspect),
                np.sin(slope) * np.sin(aspect),
                np.sin(slope) * np.cos(aspect),
                np.log1p(np.maximum(water, 0.0)),
                np.sign(vertical) * np.log1p(np.abs(vertical)),
                np.log1p(np.maximum(roads, 0.0)),
                np.log1p(np.maximum(fire, 0.0)),
                np.sqrt(water * water + vertical * vertical),
                a[:, 0:1] - vertical,
                roads - fire,
                roads + fire,
                np.minimum(roads, fire),
                water - roads,
                water - fire,
                vertical / (water + 1.0),
                a[:, 6:7] - a[:, 8:9],
                a[:, 6:7] + a[:, 7:8] + a[:, 8:9],
            ),
            axis=1,
        )
        return a, extras

    def _features(self, X):
        a, extras = self._raw_features(X)
        numeric = np.clip((a[:, :10] - self.mean) / self.std, -12.0, 12.0)
        extras = np.clip(
            (extras - self.extra_mean) / self.extra_std, -12.0, 12.0
        )
        return np.ascontiguousarray(
            np.concatenate((numeric, a[:, 10:54], extras), axis=1),
            dtype=np.float32,
        )

    @staticmethod
    def _state(model):
        return {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

    def _train(
        self, x, y, knots, seed, scale, epochs, deadline,
        validation=None, schedule_epochs=None
    ):
        torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(seed)

        model = _Network(x.shape[1], knots, scale).to(self.device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0013, weight_decay=0.01
        )
        schedule_epochs = schedule_epochs or epochs
        best_score = float("inf")
        best_epoch = 0
        best_state = None
        completed = 0
        duration = 0.0
        ema = None
        ema_updates = 0

        for epoch in range(epochs):
            if completed and time.monotonic() + max(2.0, duration * 1.2) >= deadline:
                break
            epoch_start = time.monotonic()
            if epoch < 6:
                lr = 0.0013 * (epoch + 1) / 6.0
            else:
                progress = min(
                    1.0, (epoch - 6) / max(1, schedule_epochs - 6)
                )
                lr = 0.000035 + 0.5 * (0.0013 - 0.000035) * (
                    1.0 + math.cos(math.pi * progress)
                )
            for group in optimizer.param_groups:
                group["lr"] = lr

            model.train()
            permutation = torch.randperm(len(y), device=self.device)
            for indices in permutation.split(256):
                optimizer.zero_grad(set_to_none=True)
                logits = model(x[indices])
                loss = nn.functional.cross_entropy(
                    logits, y[indices], label_smoothing=0.015
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            completed = epoch + 1
            model.eval()
            if validation is not None:
                vx, vy = validation
                with torch.inference_mode():
                    loss_sum = torch.zeros((), device=self.device)
                    correct = torch.zeros((), device=self.device)
                    for start in range(0, len(vy), 1024):
                        target = vy[start:start + 1024]
                        logits = model(vx[start:start + 1024])
                        loss_sum += nn.functional.cross_entropy(
                            logits, target, reduction="sum"
                        )
                        correct += (logits.argmax(1) == target).sum()
                    nll = loss_sum.item() / len(vy)
                    error = 1.0 - correct.item() / len(vy)
                    score = error + 0.12 * nll

                if score < best_score - 0.00005:
                    best_score = score
                    best_epoch = completed
                    best_state = self._state(model)
                if completed >= 150 and completed - best_epoch >= 85:
                    break
            elif completed >= max(1, epochs - 9):
                with torch.no_grad():
                    current = model.state_dict()
                    ema_updates += 1
                    if ema is None:
                        ema = self._state(model)
                    else:
                        for key in ema:
                            ema[key].lerp_(current[key], 1.0 / ema_updates)

            if self.device == "cuda":
                torch.cuda.synchronize()
            duration = time.monotonic() - epoch_start

        if validation is not None and best_state is not None:
            model.load_state_dict(best_state)
        elif ema is not None:
            model.load_state_dict(ema)

        model = model.cpu().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model, best_epoch or completed, best_score, completed

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4020.0
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        seed = int(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        a, extras = self._raw_features(X_train)
        labels = np.asarray(y_train, dtype=np.int64)
        self.mean = a[:, :10].mean(0, dtype=np.float64).astype(np.float32)
        self.std = np.maximum(
            a[:, :10].std(0, dtype=np.float64).astype(np.float32), 1e-5
        )
        self.extra_mean = extras.mean(0, dtype=np.float64).astype(np.float32)
        self.extra_std = np.maximum(
            extras.std(0, dtype=np.float64).astype(np.float32), 1e-5
        )
        features = self._features(a)
        knots_array = np.quantile(
            features[:, :10], np.linspace(0.0, 1.0, 33), axis=0
        ).T.astype(np.float32)
        knots = torch.from_numpy(knots_array)
        x = torch.as_tensor(features, device=self.device)
        y = torch.as_tensor(labels, dtype=torch.long, device=self.device)

        counts = np.bincount(labels, minlength=7)
        stratify = labels if counts[counts > 0].min() >= 2 else None
        train_indices, valid_indices = train_test_split(
            np.arange(len(labels)),
            test_size=0.16,
            random_state=seed + 913,
            stratify=stratify,
        )
        ti = torch.as_tensor(train_indices, device=self.device)
        vi = torch.as_tensor(valid_indices, device=self.device)
        tx, ty = x[ti], y[ti]
        vx, vy = x[vi], y[vi]

        pilot_epochs = 320 if self.device == "cuda" else 160
        scales = (0.35, 0.85)
        pilots = []
        for i, scale in enumerate(scales):
            remaining = deadline - time.monotonic()
            if i and remaining < 120.0:
                break
            allowance = min(
                remaining * 0.24, 650.0 if self.device == "cuda" else 800.0
            )
            model, best_epoch, score, completed = self._train(
                tx, ty, knots, seed + 101 + i * 7919, scale,
                pilot_epochs, min(deadline, time.monotonic() + allowance),
                validation=(vx, vy),
            )
            pilots.append((score, best_epoch, scale, model, completed))

        pilots.sort(key=lambda item: item[0])
        self.models = []
        del tx, ty, vx, vy, ti, vi
        member_count = 4 if self.device == "cuda" else 2

        for member in range(member_count):
            remaining = deadline - time.monotonic()
            if remaining < 20.0:
                break
            choice = pilots[member % len(pilots)]
            selected_epochs = choice[1]
            target_epochs = max(70, min(380, int(selected_epochs * 1.08)))
            allowance = remaining / (member_count - member)
            member_deadline = min(deadline, time.monotonic() + allowance)
            model, _, _, completed = self._train(
                x, y, knots, seed + 1009 + member * 15427,
                choice[2], target_epochs, member_deadline,
                schedule_epochs=max(
                    target_epochs, int(pilot_epochs * 1.08)
                ),
            )
            if completed >= 15:
                self.models.append(model)

        if not self.models:
            self.models = [pilots[0][3]]

        self.classes_ = np.arange(7, dtype=np.int64)
        del pilots, x, y
        if self.device == "cuda":
            torch.cuda.empty_cache()

        with torch.inference_mode():
            warmup = torch.from_numpy(features[:1])
            for model in self.models:
                model(warmup)
        return self

    @torch.inference_mode()
    def predict(self, X):
        features = self._features(X)
        result = np.empty(len(features), dtype=np.int64)
        x = torch.from_numpy(features)
        for index in range(len(features)):
            row = x[index:index + 1]
            probabilities = torch.zeros((1, 7), dtype=torch.float32)
            for model in self.models:
                probabilities.add_(model(row).softmax(dim=1))
            result[index] = probabilities.argmax(dim=1).item()
        return result
