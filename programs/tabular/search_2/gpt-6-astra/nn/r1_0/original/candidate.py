import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import StratifiedShuffleSplit


class _ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        z = self.fc1(self.norm(x))
        z = F.silu(z)
        z = self.dropout(z)
        z = self.fc2(z)
        return x + self.dropout(z) * 0.5


class _Network(nn.Module):
    def __init__(self, width=256, frequencies=12, dropout=0.10):
        super().__init__()
        base = torch.exp(
            torch.linspace(math.log(0.4), math.log(14.0), frequencies)
        )
        initial = base.unsqueeze(0).repeat(10, 1)
        initial = initial * torch.exp(torch.randn_like(initial) * 0.12)
        self.frequency = nn.Parameter(initial)
        self.phase = nn.Parameter(torch.zeros(10, frequencies))
        self.input = nn.Linear(64 + 20 * frequencies, width)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(width, dropout) for _ in range(3)]
        )
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 7)

    def forward(self, x):
        angle = x[:, :10, None] * self.frequency + self.phase
        periodic = torch.cat((angle.sin(), angle.cos()), dim=-1).flatten(1)
        z = F.silu(self.input(torch.cat((x, periodic), dim=1)))
        for block in self.blocks:
            z = block(z)
        return self.output(F.silu(self.norm(z)))


class Classifier:
    def __init__(self):
        self.models = []

    def _fit_transform(self, X):
        numeric = np.asarray(X[:, :10], dtype=np.float64)
        self.mean = numeric.mean(axis=0)
        self.std = np.maximum(numeric.std(axis=0), 1.0)
        self.log_scale = np.maximum(np.median(np.abs(numeric), axis=0), 1.0)
        transformed = np.arcsinh(numeric / self.log_scale)
        self.log_mean = transformed.mean(axis=0)
        self.log_std = np.maximum(transformed.std(axis=0), 0.05)

    def _transform(self, X):
        X = np.asarray(X)
        numeric = np.asarray(X[:, :10], dtype=np.float64)
        continuous = (numeric - self.mean) / self.std
        transformed = (
            np.arcsinh(numeric / self.log_scale) - self.log_mean
        ) / self.log_std
        return np.ascontiguousarray(
            np.concatenate(
                (
                    np.clip(continuous, -12.0, 12.0),
                    np.clip(transformed, -12.0, 12.0),
                    X[:, 10:54],
                ),
                axis=1,
            ),
            dtype=np.float32,
        )

    def _new_model(self, seed):
        torch.manual_seed(int(seed))
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        return _Network().to(self.device)

    def _optimizer(self, model):
        decay, no_decay = [], []
        for name, parameter in model.named_parameters():
            if parameter.ndim < 2 or name in ("frequency", "phase"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.008},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=0.001,
        )

    def _epoch(self, model, optimizer, x, y, lr):
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = lr

        order = torch.randperm(len(y), device=self.device)
        for ids in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[ids])
            loss = F.cross_entropy(logits, y[ids], label_smoothing=0.01)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

    @torch.inference_mode()
    def _validation_loss(self, model, x, y):
        model.eval()
        total = torch.zeros((), device=self.device)
        for start in range(0, len(y), 1024):
            logits = model(x[start:start + 1024])
            total += F.cross_entropy(
                logits, y[start:start + 1024], reduction="sum"
            )
        return float(total.cpu()) / len(y)

    @staticmethod
    def _state(model):
        return {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }

    def fit(self, X_train, y_train, seed=0):
        started = time.monotonic()
        deadline = started + 4100.0
        torch.set_num_threads(1)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        if X_train.ndim != 2 or X_train.shape[1] != 54:
            raise ValueError("Expected X_train with shape (N, 54).")
        if y_train.ndim != 1 or len(y_train) != len(X_train):
            raise ValueError("Expected one label per training sample.")
        if len(y_train) == 0:
            raise ValueError("Training data must not be empty.")
        if np.any(y_train < 0) or np.any(y_train > 6):
            raise ValueError("Labels must be integers from 0 through 6.")

        self.models = []
        self.constant_label = None
        classes, counts = np.unique(y_train, return_counts=True)
        if len(classes) == 1:
            self.constant_label = int(classes[0])
            return self

        can_validate = len(y_train) >= 100 and int(counts.min()) >= 2
        schedule = []
        best_epoch = 0
        validation_model = None
        best_state = None

        if can_validate:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=0.16, random_state=int(seed)
            )
            train_ids, valid_ids = next(
                splitter.split(X_train, y_train)
            )
            self._fit_transform(X_train[train_ids])
            features = self._transform(X_train)
            x = torch.as_tensor(features, device=self.device)
            y = torch.as_tensor(y_train, device=self.device)
            train_index = torch.as_tensor(train_ids, device=self.device)
            valid_index = torch.as_tensor(valid_ids, device=self.device)
            xt, yt = x[train_index], y[train_index]
            xv, yv = x[valid_index], y[valid_index]

            validation_model = self._new_model(seed + 103)
            optimizer = self._optimizer(validation_model)
            best_loss = float("inf")
            plateau_best = float("inf")
            plateau_count = 0
            lr = 0.001
            validation_deadline = min(deadline - 180.0, started + 1100.0)

            for epoch in range(420):
                if epoch > 0 and time.monotonic() >= validation_deadline:
                    break
                effective_lr = lr * min(1.0, (epoch + 1) / 5.0)
                schedule.append(effective_lr)
                self._epoch(
                    validation_model, optimizer, xt, yt, effective_lr
                )
                loss = self._validation_loss(validation_model, xv, yv)

                if loss < best_loss:
                    best_loss = loss
                    best_epoch = epoch + 1
                    best_state = self._state(validation_model)

                if loss < plateau_best - 0.001:
                    plateau_best = loss
                    plateau_count = 0
                else:
                    plateau_count += 1

                if plateau_count >= 18:
                    lr = max(lr * 0.5, 0.000025)
                    plateau_count = 0

                if epoch + 1 >= 100 and epoch + 1 - best_epoch >= 70:
                    break

            del optimizer, xt, yt, xv, yv, x, y
            del train_index, valid_index, features

        if best_epoch:
            schedule = schedule[:best_epoch]
        else:
            schedule = [
                0.001
                * min(1.0, (epoch + 1) / 5.0)
                * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * epoch / 179)))
                for epoch in range(180)
            ]

        self._fit_transform(X_train)
        features = self._transform(X_train)
        x = torch.as_tensor(features, device=self.device)
        y = torch.as_tensor(y_train, device=self.device)

        del validation_model, best_state
        durations = []
        target_models = 3 if self.device.type == "cuda" else 2

        for member in range(target_models):
            remaining = deadline - time.monotonic()
            if member > 0:
                estimated = max(durations) * len(schedule)
                if remaining < estimated * 1.15 + 15.0:
                    break

            model = self._new_model(seed + 1009 + member * 7919)
            optimizer = self._optimizer(model)
            ema = None
            ema_count = 0
            averaging_start = max(0, len(schedule) - min(15, len(schedule) // 5))
            completed = 0

            for epoch, lr in enumerate(schedule):
                if completed > 0 and time.monotonic() >= deadline - 12.0:
                    break

                epoch_started = time.monotonic()
                self._epoch(model, optimizer, x, y, lr)

                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                durations.append(time.monotonic() - epoch_started)
                if len(durations) > 30:
                    durations.pop(0)

                completed += 1
                if epoch >= averaging_start:
                    with torch.no_grad():
                        if ema is None:
                            ema = {
                                name: tensor.detach().clone()
                                for name, tensor in model.state_dict().items()
                            }
                            ema_count = 1
                        else:
                            ema_count += 1
                            for name, tensor in model.state_dict().items():
                                ema[name].lerp_(tensor.detach(), 1.0 / ema_count)

            if ema is not None:
                model.load_state_dict(ema)

            model.eval()
            model.to(device="cpu", dtype=torch.float32)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.models.append(model)

            del optimizer, ema
            if time.monotonic() >= deadline - 12.0:
                break

        del x, y, features
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self

    @torch.inference_mode()
    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != 54:
            raise ValueError("Expected X with shape (N, 54).")
        if self.constant_label is not None:
            return np.full(len(X), self.constant_label, dtype=np.int64)
        if not self.models:
            raise RuntimeError("Call fit before predict.")
        if len(X) == 0:
            return np.empty(0, dtype=np.int64)

        features = torch.from_numpy(self._transform(X))
        result = np.empty(len(X), dtype=np.int64)

        # Each sample follows the same arithmetic path for every call shape.
        for index in range(len(X)):
            row = features[index:index + 1]
            probabilities = self.models[0](row).softmax(dim=1)
            for model in self.models[1:]:
                probabilities.add_(model(row).softmax(dim=1))
            result[index] = int(probabilities.argmax(dim=1).item())

        return result
