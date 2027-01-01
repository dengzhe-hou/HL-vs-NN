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
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(self.norm(x))
        h = torch.nn.functional.silu(h)
        h = self.dropout(h)
        h = self.fc2(h)
        return x + self.dropout(h)


class _Network(nn.Module):
    def __init__(self, input_dim, width=256, dropout=0.12):
        super().__init__()
        self.input = nn.Linear(input_dim, width)
        self.blocks = nn.ModuleList([
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
            _ResidualBlock(width, dropout),
        ])
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 7)

    def forward(self, x):
        x = torch.nn.functional.silu(self.input(x))
        for block in self.blocks:
            x = block(x)
        return self.output(torch.nn.functional.silu(self.norm(x)))


class Classifier:
    def __init__(self):
        self.models = []

    def _fit_features(self, X):
        numerical = np.asarray(X[:, :10], dtype=np.float64)
        self.mean = numerical.mean(axis=0).astype(np.float32)
        self.scale = numerical.std(axis=0).clip(1.0).astype(np.float32)

        quantiles = np.linspace(0.0, 1.0, 33)
        knots = np.quantile(numerical, quantiles, axis=0).T
        self.lower = knots[:, :-1].astype(np.float32)
        self.interval = np.maximum(
            knots[:, 1:] - knots[:, :-1], 1.0
        ).astype(np.float32)
        self.frequencies = (
            np.asarray([0.25, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float32)
            * np.float32(math.pi)
        )

    def _features(self, X):
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        numerical = X[:, :10]
        standardized = (numerical - self.mean) / self.scale

        ramps = (
            numerical[:, :, None] - self.lower[None, :, :]
        ) / self.interval[None, :, :]
        ramps = (np.clip(ramps, 0.0, 1.0) - 0.5) * 0.5

        angles = standardized[:, :, None] * self.frequencies[None, None, :]
        sine = np.sin(angles) * np.float32(0.25)
        cosine = np.cos(angles) * np.float32(0.25)

        aspect = numerical[:, 1:2] * np.float32(math.pi / 180.0)
        features = np.concatenate(
            [
                standardized,
                X[:, 10:],
                ramps.reshape(n, 320),
                sine.reshape(n, 60),
                cosine.reshape(n, 60),
                np.sin(aspect),
                np.cos(aspect),
            ],
            axis=1,
        )
        return np.ascontiguousarray(features, dtype=np.float32)

    @staticmethod
    def _snapshot(model):
        return {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    def _train_epoch(self, model, optimizer, x, y, generator, batch_size):
        model.train()
        order = torch.randperm(
            len(y), generator=generator, device=self.device
        )
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = torch.nn.functional.cross_entropy(
                logits, y[indices], label_smoothing=0.01
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

    @torch.inference_mode()
    def _validate(self, model, x, y):
        model.eval()
        logits = torch.cat([
            model(part) for part in x.split(1024)
        ])
        error = (logits.argmax(1) != y).float().mean().item()
        loss = torch.nn.functional.cross_entropy(logits, y).item()
        return error, loss

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4050.0
        torch.set_num_threads(1)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.models = []
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        self._fit_features(X_train)
        features = self._features(X_train)
        input_dim = features.shape[1]
        x = torch.from_numpy(features).to(self.device)
        y = torch.from_numpy(y_train).to(self.device)

        indices = np.arange(len(y_train))
        train_indices, valid_indices = train_test_split(
            indices,
            test_size=0.16,
            random_state=int(seed),
            stratify=y_train,
        )
        train_indices = torch.as_tensor(
            train_indices, dtype=torch.long, device=self.device
        )
        valid_indices = torch.as_tensor(
            valid_indices, dtype=torch.long, device=self.device
        )
        xt, yt = x[train_indices], y[train_indices]
        xv, yv = x[valid_indices], y[valid_indices]

        scout = _Network(input_dim).to(self.device)
        optimizer = torch.optim.AdamW(
            scout.parameters(), lr=0.0015, weight_decay=0.008
        )
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed) + 101)

        best_score = float("inf")
        best_epoch = 1
        best_state = None
        epochs_without_improvement = 0
        reductions = 0
        epoch_times = []
        scout_deadline = min(deadline, started + 1150.0)

        for epoch in range(1, 321):
            epoch_started = time.monotonic()
            self._train_epoch(
                scout, optimizer, xt, yt, generator, batch_size=256
            )
            error, loss = self._validate(scout, xv, yv)
            score = error + 0.025 * loss

            if score < best_score - 0.00005:
                best_score = score
                best_epoch = epoch
                best_state = self._snapshot(scout)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= 18:
                reductions += 1
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
                epochs_without_improvement = 0

            epoch_times.append(time.monotonic() - epoch_started)
            expected_epoch = max(epoch_times[-5:])
            if reductions >= 5:
                break
            if time.monotonic() + expected_epoch >= scout_deadline:
                break

        del optimizer, xt, yt, xv, yv

        target_epochs = min(360, max(80, int(math.ceil(best_epoch * 1.12))))
        epoch_estimate = max(
            0.01,
            float(np.median(epoch_times[-10:])) / 0.84,
        )
        remaining = deadline - time.monotonic()
        affordable_models = int(
            remaining / max(1.0, target_epochs * epoch_estimate * 1.15)
        )
        number_models = max(1, min(4, affordable_models))

        for member in range(number_models):
            remaining = deadline - time.monotonic()
            if remaining < max(3.0, epoch_estimate * 2):
                break

            member_seed = int(seed) + 1009 * (member + 1)
            torch.manual_seed(member_seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(member_seed)

            model = _Network(
                input_dim,
                width=256,
                dropout=0.10 if member % 2 == 0 else 0.14,
            ).to(self.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.0015, weight_decay=0.008
            )
            generator = torch.Generator(device=self.device)
            generator.manual_seed(member_seed + 37)

            models_left = number_models - member
            allocated_seconds = remaining / models_left
            epochs = min(
                target_epochs,
                max(1, int(allocated_seconds / (epoch_estimate * 1.1))),
            )
            member_deadline = min(
                deadline, time.monotonic() + allocated_seconds
            )
            completed_epochs = 0
            measured_times = []

            for epoch in range(epochs):
                epoch_started = time.monotonic()
                warmup = min(1.0, (epoch + 1) / 5.0)
                progress = epoch / max(1, epochs - 1)
                lr = warmup * (
                    0.000025
                    + 0.5 * (0.0015 - 0.000025)
                    * (1.0 + math.cos(math.pi * progress))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                self._train_epoch(
                    model, optimizer, x, y, generator, batch_size=256
                )
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                completed_epochs += 1
                measured_times.append(time.monotonic() - epoch_started)
                next_epoch_time = max(measured_times[-5:])
                if time.monotonic() + next_epoch_time >= member_deadline:
                    break

            del optimizer
            if completed_epochs >= max(1, min(30, epochs // 2)):
                model.eval().cpu()
                for parameter in model.parameters():
                    parameter.requires_grad_(False)
                self.models.append(model)
            else:
                del model

            if measured_times:
                epoch_estimate = float(np.median(measured_times[-10:]))

        if not self.models:
            if best_state is not None:
                scout.load_state_dict(best_state)
            scout.eval().cpu()
            for parameter in scout.parameters():
                parameter.requires_grad_(False)
            self.models.append(scout)

        del x, y
        self.device = torch.device("cpu")
        self.classes_ = np.arange(7, dtype=np.int64)
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        result = np.empty(len(X), dtype=np.int64)
        if not len(X):
            return result

        for start in range(0, len(X), 1024):
            features = torch.from_numpy(self._features(X[start:start + 1024]))
            for offset in range(len(features)):
                row = features[offset:offset + 1]
                probabilities = None
                for model in self.models:
                    current = model(row).softmax(dim=1)
                    if probabilities is None:
                        probabilities = current
                    else:
                        probabilities.add_(current)
                result[start + offset] = int(probabilities.argmax(dim=1).item())
        return result
